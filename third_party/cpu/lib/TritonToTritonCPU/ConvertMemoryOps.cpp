#include "TypeConverter.h"

#include "cpu/include/TritonToTritonCPU/Passes.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "cpu/include/ScalarizePass/ScalarizeInterface.h"

#define DEBUG_TYPE "convert-memory-ops"

namespace mlir {
namespace triton {
namespace cpu {
#define GEN_PASS_DEF_CONVERTMEMORYOPS
#include "cpu/include/TritonToTritonCPU/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

// TRITON_CONTIG_RUNS: an access that is contiguous only in runs shorter than
// the row (e.g. x0 = xindex % 64 in a transpose, contiguity 64 of a 512-wide
// block) is lowered as one vector load/store per run, each from a scalar start
// address, instead of a gather/scatter of a full vector of pointers. Returns
// the run length, or 0 when the access does not qualify.
template <class OpTy>
int64_t getContiguousRunLength(AxisInfo *axisInfo, OpTy op) {
  if (!axisInfo || !getenv("TRITON_CONTIG_RUNS"))
    return 0;
  mlir::Type type = getMemoryOpType(op);
  if (!hasShape(type))
    return 0;
  int64_t rowLen = getShape(type).back();
  int64_t run = axisInfo->getContiguity().back();
  if (run < 8 || run >= rowLen || rowLen % run != 0)
    return 0;
  return run;
}

// Printing flags for the debug dump: name SSA values after their NameLoc
// (%a_16, %rm_7, ...), like the TRITON_KERNEL_DUMP files, instead of %0, %1.
OpPrintingFlags debugPrintingFlags() {
  return OpPrintingFlags().printNameLocAsPrefix(true);
}

// Debug dump of one op, `prefix` then the op on one line.
LLVM_ATTRIBUTE_UNUSED void printOpLine(StringRef prefix, Operation *op,
                                       unsigned indent = 0) {
  llvm::dbgs().indent(indent) << prefix;
  op->print(llvm::dbgs(), debugPrintingFlags());
  llvm::dbgs() << "\n";
}

// Mask of the row at `rowIndices` (indices of all dims but the last) of an
// n-D memory op whose mask is a triton_cpu.tail_mask (see AnalyzeTailMasks),
// built from the bounds instead of extracted from the n-D mask:
//  - all leading dims are 1: the row is the whole mask, so shape_cast the
//    converted mask (other users of the same tail mask, e.g. tl.where, then
//    share one vector.create_mask);
//  - otherwise: create_mask(row inside the leading bounds ? last bound : 0).
// Returns null when the mask is not a tail_mask.
static Value getTailRowMask(Value mask, Value convertedMask,
                            ArrayRef<int64_t> shape,
                            ArrayRef<int64_t> rowIndices, Location loc,
                            ConversionPatternRewriter &rewriter);

// The body of getTailRowMask; getTailRowMask wraps it with the debug dump.
static Value getTailRowMaskImpl(Value mask, Value convertedMask,
                                ArrayRef<int64_t> shape,
                                ArrayRef<int64_t> rowIndices, Location loc,
                                ConversionPatternRewriter &rewriter) {
  // Under -debug-only=convert-memory-ops: which case is taken, inside the
  // getTailRowMask block.
  auto note = [&](const Twine &what) {
    (void)what;
    LLVM_DEBUG(llvm::dbgs().indent(6) << what << "\n");
  };
  auto tailMask = mask ? mask.getDefiningOp<triton::cpu::TailMaskOp>() : nullptr;
  if (!tailMask)
    return nullptr;
  LLVM_DEBUG({
    llvm::dbgs().indent(6) << "is TailMaskOp: ";
    tailMask->print(llvm::dbgs(), debugPrintingFlags());
    llvm::dbgs() << "\n";
  });
  auto rowMaskTy = VectorType::get(shape.back(), rewriter.getI1Type());
  if (llvm::all_of(shape.drop_back(), [](int64_t d) { return d == 1; }))
    return vector::ShapeCastOp::create(rewriter, loc, rowMaskTy, convertedMask);
  note("row mask = create_mask(row inside the leading bounds ? last bound : 0)");

  auto bounds = tailMask.getBounds();
  auto i32Ty = rewriter.getI32Type();
  Value rowOn = arith::ConstantIntOp::create(rewriter, loc, rewriter.getI1Type(), 1);
  for (auto [bound, idx] : llvm::zip(bounds.drop_back(), rowIndices)) {
    Value idxVal = arith::ConstantIntOp::create(rewriter, loc, i32Ty, idx);
    Value inside = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::sgt, bound, idxVal);
    rowOn = arith::AndIOp::create(rewriter, loc, rowOn, inside);
    LLVM_DEBUG({
      llvm::dbgs().indent(6) << "row on if ";
      bound.printAsOperand(llvm::dbgs(), debugPrintingFlags());
      llvm::dbgs() << " > " << idx << "\n";
    });
  }
  Value zero = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
  Value len =
      arith::SelectOp::create(rewriter, loc, rowOn, bounds.back(), zero);
  Value lenIdx = arith::IndexCastOp::create(rewriter, loc,
                                            rewriter.getIndexType(), len);
  LLVM_DEBUG({
    llvm::dbgs().indent(6) << "len = row on ? ";
    bounds.back().printAsOperand(llvm::dbgs(), debugPrintingFlags());
    llvm::dbgs() << " : 0\n";
  });
  return vector::CreateMaskOp::create(rewriter, loc, rowMaskTy,
                                      ValueRange{lenIdx});
}

// Under -debug-only=convert-memory-ops, each call is dumped as a block with
// the row it builds the mask for, the case taken and the mask built:
//     getTailRowMask row=[1] {
//       is TailMaskOp: %a_21 = triton_cpu.tail_mask %a_19, %a_20 : tensor<8x16xi1>
//       row mask = create_mask(row inside the leading bounds ? last bound : 0)
//       row on if %a_19 > 1
//       len = row on ? %a_20 : 0
//       built: %a_26 = vector.create_mask %a_25 : vector<16xi1>
//     }
static Value getTailRowMask(Value mask, Value convertedMask,
                            ArrayRef<int64_t> shape,
                            ArrayRef<int64_t> rowIndices, Location loc,
                            ConversionPatternRewriter &rewriter) {
  LLVM_DEBUG({
    llvm::dbgs().indent(4) << "getTailRowMask row=[";
    llvm::interleaveComma(rowIndices, llvm::dbgs());
    llvm::dbgs() << "] {\n";
  });
  Value res = getTailRowMaskImpl(mask, convertedMask, shape, rowIndices, loc,
                                 rewriter);
  LLVM_DEBUG({
    if (Operation *def = res ? res.getDefiningOp() : nullptr)
      printOpLine("built: ", def, 6);
    llvm::dbgs().indent(4) << "}\n";
  });
  return res;
}

template <typename OpT>
struct MemoryOpConversion : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;
  using OpConversionPattern<OpT>::getContext;
  using OpConversionPattern<OpT>::getTypeConverter;

  MemoryOpConversion(ModuleAxisInfoAnalysis &axisInfoAnalysis,
                     TypeConverter &typeConverter, MLIRContext *context,
                     bool useGatherScatter, bool assumeInBounds)
      : OpConversionPattern<OpT>(typeConverter, context),
        axisAnalysis(axisInfoAnalysis) {
    this->useGatherScatter = useGatherScatter;
    this->assumeInBounds = assumeInBounds;
  }

  Value extractScalarPointer(Location loc, Value ptrs,
                             ArrayRef<int64_t> indices,
                             ConversionPatternRewriter &rewriter) const {
    // If we build a vector of pointers and the extract a pointer from it, then
    // compiler doesn't always optimize it to a simple scalar pointer
    // computation. Here we try to follow a data flow of the tensor to rebuild a
    // scalar pointer for more efficient resulting code.
    if (canComputeScalarValue(ptrs)) {
      return computeScalarValue(ptrs.getDefiningOp(), ptrs, indices, rewriter);
    }

    // Fall back to a scalar pointer extraction from the vector.
    Value ptr = vector::ExtractOp::create(
        rewriter, loc, rewriter.getRemappedValue(ptrs), indices);
    auto ptrTy = dyn_cast<RankedTensorType>(ptrs.getType()).getElementType();
    ptr = IntToPtrOp::create(rewriter, loc, ptrTy, ptr);
    return ptr;
  }

  Value convertOtherVal(triton::LoadOp loadOp,
                        ConversionPatternRewriter &rewriter) const {
    if (loadOp.getOther())
      return rewriter.getRemappedValue(loadOp.getOther());

    auto resTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(loadOp.getType()));
    return arith::ConstantOp::create(
        rewriter, loadOp.getLoc(), resTy,
        SplatElementsAttr::get(resTy,
                               rewriter.getZeroAttr(resTy.getElementType())));
  }

  Value createAlloca(Location loc, MemRefType ty, Operation *before,
                     ConversionPatternRewriter &rewriter) const {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(before);
    return memref::AllocaOp::create(
        rewriter, loc, ty, rewriter.getIntegerAttr(rewriter.getI64Type(), 64));
  }

  // If tensor is not null and its element cannot be recomputed in a scalar
  // loop, then store it to a temporary buffer.
  Value maybeStoreVecToTempBuf(Location loc, Value vals, Value zeroIdx,
                               Operation *allocaPoint,
                               ConversionPatternRewriter &rewriter) const {
    if (!vals || canComputeScalarValue(vals))
      return nullptr;

    auto vec = rewriter.getRemappedValue(vals);
    auto vecTy = cast<VectorType>(vec.getType());
    auto elemTy = vecTy.getElementType();
    // Memref of i1 assumes one element per byte when we load/store element,
    // but vector store (through transfer write) would write 1 bit per element.
    if (elemTy.isInteger(1)) {
      elemTy = rewriter.getI8Type();
      vec = arith::ExtUIOp::create(
          rewriter, loc, VectorType::get(vecTy.getShape(), elemTy), vec);
    }
    auto memRefTy = MemRefType::get(vecTy.getShape(), elemTy);
    Value memRef = createAlloca(vals.getLoc(), memRefTy, allocaPoint, rewriter);
    SmallVector<Value> indices(vecTy.getRank(), zeroIdx);
    vector::TransferWriteOp::create(rewriter, vals.getLoc(), vec, memRef,
                                    indices);
    return memRef;
  }

  void castToIndex(ValueRange values, SmallVectorImpl<Value> &indexValues,
                   ConversionPatternRewriter &rewriter, Location loc) const {
    Type indexTy = rewriter.getIndexType();
    for (Value v : values)
      indexValues.push_back(
          arith::IndexCastOp::create(rewriter, loc, indexTy, v));
  }

  Value extractMemRef(MakeTensorDescOp makeDescOp,
                      ConversionPatternRewriter &rewriter) const {
    // TODO: Extend shape analysis to handle tensor descriptors?
    auto getConstOrDynamic = [&](Value v) {
      if (auto maybeConst = getConstantIntValue(rewriter.getRemappedValue(v)))
        return *maybeConst;
      return ShapedType::kDynamic;
    };
    SmallVector<int64_t> shape, strides;
    llvm::transform(makeDescOp.getShape(), std::back_inserter(shape),
                    getConstOrDynamic);
    llvm::transform(makeDescOp.getStrides(), std::back_inserter(strides),
                    getConstOrDynamic);

    auto memRefTy = MemRefType::get(
        shape, makeDescOp.getType().getSignlessBlockType().getElementType(),
        StridedLayoutAttr::get(getContext(), /*offset=*/0, strides));

    return ExtractMemRefOp::create(rewriter, makeDescOp.getLoc(), memRefTy,
                                   rewriter.getRemappedValue(makeDescOp));
  }

protected:
  ModuleAxisInfoAnalysis &axisAnalysis;
  bool useGatherScatter;
  bool assumeInBounds;
};

struct LoadOpConversion : public MemoryOpConversion<triton::LoadOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(triton::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Under -debug-only=convert-memory-ops: the load, the lowering chosen and
    // the ops it creates.
    LLVM_DEBUG(printOpLine("tt.load: ", loadOp));
    auto ptr = loadOp.getPtr();
    auto axisInfo = axisAnalysis.getAxisInfo(ptr);
    if (isContiguousRowMajorAccess(axisInfo, loadOp)) {
      LLVM_DEBUG(llvm::dbgs().indent(2) << "contiguous row-major: one "
                                           "vector load per row\n");
      return lowerToContiguousRowMajor(loadOp, rewriter);
    }
    if (int64_t run = getContiguousRunLength(axisInfo, loadOp)) {
      LLVM_DEBUG(llvm::dbgs().indent(2) << "contiguous runs of " << run
                                        << ": one vector load per run\n");
      return lowerToContiguousRuns(loadOp, run, rewriter);
    }
    if (useGatherScatter && succeeded(lowerToGather(loadOp, rewriter))) {
      return success();
    }
    return lowerToScalarLoads(loadOp, rewriter);
  }

  LogicalResult
  lowerToContiguousRowMajor(triton::LoadOp loadOp,
                            ConversionPatternRewriter &rewriter) const {
    // This is an experimental code that covers only a simple case of axis info
    // usage to demostrate load by tensor of pointers transformation into vector
    // loads.
    // TODO: Support more cases.
    // TODO: Make separate pass to produce block pointer stores?
    auto loc = loadOp.getLoc();
    auto vecTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(loadOp.getType()));
    auto shape = vecTy.getShape();

    auto strides = computeStrides(shape);
    int64_t numElems = vecTy.getNumElements();
    Type subVecTy = VectorType::get(shape.back(), vecTy.getElementType());
    Type memRefTy = MemRefType::get(shape.back(), vecTy.getElementType());
    Value mask = loadOp.getMask() ? rewriter.getRemappedValue(loadOp.getMask())
                                  : nullptr;
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value defaultVal = convertOtherVal(loadOp, rewriter);
    Value res = defaultVal;
    for (int64_t idx = 0; idx < numElems; idx += shape.back()) {
      auto indices = delinearize(idx, strides);
      SmallVector<int64_t> subIndices(indices.begin(),
                                      indices.begin() + indices.size() - 1);
      auto ptr = extractScalarPointer(loc, loadOp.getPtr(), indices, rewriter);
      Value memRef =
          triton::cpu::PtrToMemRefOp::create(rewriter, loc, memRefTy, ptr);
      Value vec;
      if (mask) {
        Value subMask = mask;
        Value passThru = defaultVal;
        if (shape.size() > 1) {
          subMask = getTailRowMask(loadOp.getMask(), mask, shape, subIndices,
                                   loc, rewriter);
          if (!subMask)
            subMask = vector::ExtractOp::create(rewriter, loc, mask, subIndices);
          passThru =
              vector::ExtractOp::create(rewriter, loc, defaultVal, subIndices);
        }
        vec = vector::MaskedLoadOp::create(rewriter, loc, subVecTy, memRef,
                                           zeroIdx, subMask, passThru);
      } else {
        vec = vector::LoadOp::create(rewriter, loc, subVecTy, memRef, zeroIdx);
      }
      LLVM_DEBUG({
        llvm::dbgs().indent(2) << "row [";
        llvm::interleaveComma(subIndices, llvm::dbgs());
        llvm::dbgs() << "]: ";
        vec.getDefiningOp()->print(llvm::dbgs(), debugPrintingFlags());
        llvm::dbgs() << "\n";
      });

      if (shape.size() > 1) {
        res = vector::InsertOp::create(rewriter, loc, vec, res, subIndices);
      } else {
        res = vec;
      }
    }

    rewriter.replaceOp(loadOp, res);
    return success();
  }

  LogicalResult lowerToContiguousRuns(triton::LoadOp loadOp, int64_t run,
                                      ConversionPatternRewriter &rewriter) const {
    auto loc = loadOp.getLoc();
    auto vecTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(loadOp.getType()));
    auto shape = vecTy.getShape();
    auto strides = computeStrides(shape);
    int64_t rowLen = shape.back();
    // bf16 vectors cannot be shuffled without zvfbfmin: move the bits as i16.
    Type elemTy = vecTy.getElementType();
    if (elemTy.isBF16())
      elemTy = rewriter.getI16Type();
    auto bitsTy = VectorType::get(shape, elemTy);
    Type runVecTy = VectorType::get(run, elemTy);
    Type runMemRefTy = MemRefType::get(run, elemTy);
    Value mask = loadOp.getMask() ? rewriter.getRemappedValue(loadOp.getMask())
                                  : nullptr;
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value defaultVal = convertOtherVal(loadOp, rewriter);
    if (bitsTy != vecTy)
      defaultVal = vector::BitCastOp::create(rewriter, loc, bitsTy, defaultVal);
    Value res = defaultVal;
    for (int64_t idx = 0; idx < vecTy.getNumElements(); idx += rowLen) {
      auto indices = delinearize(idx, strides);
      SmallVector<int64_t> rowIdx(indices.begin(), indices.end() - 1);
      Value rowMask = mask, rowDefault = defaultVal;
      if (shape.size() > 1) {
        rowDefault = vector::ExtractOp::create(rewriter, loc, defaultVal, rowIdx);
        if (mask)
          rowMask = vector::ExtractOp::create(rewriter, loc, mask, rowIdx);
      }
      for (int64_t off = 0; off < rowLen; off += run) {
        indices.back() = off;
        auto ptr = extractScalarPointer(loc, loadOp.getPtr(), indices, rewriter);
        Value memRef =
            triton::cpu::PtrToMemRefOp::create(rewriter, loc, runMemRefTy, ptr);
        Value vec;
        if (mask) {
          Value runMask = vector::ExtractStridedSliceOp::create(
              rewriter, loc, rowMask, {off}, {run}, {1});
          Value passThru = vector::ExtractStridedSliceOp::create(
              rewriter, loc, rowDefault, {off}, {run}, {1});
          vec = vector::MaskedLoadOp::create(rewriter, loc, runVecTy, memRef,
                                             zeroIdx, runMask, passThru);
        } else {
          vec = vector::LoadOp::create(rewriter, loc, runVecTy, memRef, zeroIdx);
        }
        res = vector::InsertStridedSliceOp::create(rewriter, loc, vec, res,
                                                   indices, {1});
      }
    }
    if (bitsTy != vecTy)
      res = vector::BitCastOp::create(rewriter, loc, vecTy, res);
    rewriter.replaceOp(loadOp, res);
    return success();
  }

  LogicalResult lowerToGather(triton::LoadOp loadOp,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = loadOp.getLoc();
    auto vecTy = dyn_cast<VectorType>(
        getTypeConverter()->convertType(loadOp.getResult().getType()));
    auto shape = vecTy.getShape();

    auto [basePtr, offset] = getMemoryBaseOffset(loadOp);

    if (!basePtr || !offset)
      return failure();

    auto pointeeType =
        dyn_cast<PointerType>(basePtr.getType()).getPointeeType();

    auto gatherBase = triton::cpu::PtrToMemRefOp::create(
        rewriter, loc, MemRefType::get({}, pointeeType), basePtr);
    auto gatherIndices = SmallVector<Value>();
    auto gatherIndexVec = rewriter.getRemappedValue(offset);

    Value gatherMask;
    if (auto loadMask = loadOp.getMask()) {
      gatherMask = rewriter.getRemappedValue(loadMask);
    } else {
      auto maskType = VectorType::get(shape, rewriter.getI1Type());
      gatherMask = arith::ConstantOp::create(
          rewriter, loc, maskType, DenseElementsAttr::get(maskType, true));
    }

    auto passThru = convertOtherVal(loadOp, rewriter);

    auto gatherOp = vector::GatherOp::create(rewriter, loc, vecTy, gatherBase,
                                             gatherIndices, gatherIndexVec,
                                             gatherMask, passThru);
    rewriter.replaceOp(loadOp, gatherOp);
    return success();
  }

  LogicalResult lowerToScalarLoads(triton::LoadOp loadOp,
                                   ConversionPatternRewriter &rewriter) const {
    // Scalar loads are not expected.
    assert(isa<RankedTensorType>(loadOp.getType()));

    auto loc = loadOp.getLoc();
    auto vecTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(loadOp.getType()));

    auto ptrs = rewriter.getRemappedValue(loadOp.getPtr());
    auto mask = loadOp.getMask() ? rewriter.getRemappedValue(loadOp.getMask())
                                 : nullptr;
    auto ptrTy =
        dyn_cast<RankedTensorType>(loadOp.getPtr().getType()).getElementType();
    auto cachePolicy = loadOp.getCachePolicyAttr();
    auto isVolatile = loadOp.getIsVolatile();

    auto loadOne = [=, &rewriter](ArrayRef<int64_t> indices, Value dst) {
      Value ptr = vector::ExtractOp::create(rewriter, loc, ptrs, indices);
      ptr = IntToPtrOp::create(rewriter, loc, ptrTy, ptr);
      Value val =
          triton::LoadOp::create(rewriter, loc, ptr, /*mask=*/Value{},
                                 /*other=*/Value{}, cachePolicy, isVolatile);
      return vector::InsertOp::create(rewriter, loc, val, dst, indices);
    };

    Value dst = convertOtherVal(loadOp, rewriter);
    int64_t numElems = vecTy.getNumElements();
    auto strides = computeStrides(vecTy.getShape());
    for (auto idx = 0; idx < numElems; ++idx) {
      auto indices = delinearize(idx, strides);
      if (!mask) {
        dst = loadOne(indices, dst);
        continue;
      }
      // Create a conditional block for load if there is a mask.
      auto predicate = vector::ExtractOp::create(rewriter, loc, mask, indices);
      auto ifOp = scf::IfOp::create(
          rewriter, loc, predicate,
          [&](OpBuilder &builder, Location loc) {
            auto result = loadOne(indices, dst).getResult();
            scf::YieldOp::create(rewriter, loc, result);
          },
          [&](OpBuilder &builder, Location loc) {
            scf::YieldOp::create(rewriter, loc, dst);
          });
      dst = ifOp.getResult(0);
    }

    rewriter.replaceOp(loadOp, dst);

    return success();
  }
};

struct StoreOpConversion : public MemoryOpConversion<triton::StoreOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(triton::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Under -debug-only=convert-memory-ops: the store, the lowering chosen
    // and the ops it creates.
    LLVM_DEBUG(printOpLine("tt.store: ", storeOp));
    auto ptr = storeOp.getPtr();
    auto axisInfo = axisAnalysis.getAxisInfo(ptr);
    if (isContiguousRowMajorAccess(axisInfo, storeOp)) {
      LLVM_DEBUG(llvm::dbgs().indent(2) << "contiguous row-major: one "
                                           "vector store per row\n");
      return lowerToContiguousRowMajor(storeOp, rewriter);
    }
    if (int64_t run = getContiguousRunLength(axisInfo, storeOp)) {
      LLVM_DEBUG(llvm::dbgs().indent(2) << "contiguous runs of " << run
                                        << ": one vector store per run\n");
      return lowerToContiguousRuns(storeOp, run, rewriter);
    }
    if (useGatherScatter && succeeded(lowerToScatter(storeOp, rewriter))) {
      return success();
    }
    return lowerToScalarStores(storeOp, rewriter);
  }

  LogicalResult
  lowerToContiguousRowMajor(triton::StoreOp storeOp,
                            ConversionPatternRewriter &rewriter) const {
    // This is an experimental code that covers only a simple case of axis info
    // usage to demostrate load by tensor of pointers transformation into vector
    // loads.
    // TODO: Support more cases.
    // TODO: Make separate pass to produce block pointer stores instead?
    auto loc = storeOp.getLoc();
    auto vals = rewriter.getRemappedValue(storeOp.getValue());
    auto vecTy = dyn_cast<VectorType>(vals.getType());
    auto shape = vecTy.getShape();

    auto strides = computeStrides(shape);
    int64_t numElems = vecTy.getNumElements();
    Type memRefTy = MemRefType::get(shape.back(), vecTy.getElementType());
    Value mask = storeOp.getMask()
                     ? rewriter.getRemappedValue(storeOp.getMask())
                     : nullptr;
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (int64_t idx = 0; idx < numElems; idx += shape.back()) {
      auto indices = delinearize(idx, strides);
      auto ptr = extractScalarPointer(loc, storeOp.getPtr(), indices, rewriter);
      Value memRef =
          triton::cpu::PtrToMemRefOp::create(rewriter, loc, memRefTy, ptr);
      indices.pop_back();
      auto val = vector::ExtractOp::create(rewriter, loc, vals, indices);

      if (mask) {
        Value subMask = mask;
        if (shape.size() > 1) {
          subMask = getTailRowMask(storeOp.getMask(), mask, shape, indices, loc,
                                   rewriter);
          if (!subMask)
            subMask = vector::ExtractOp::create(rewriter, loc, mask, indices);
        }
        auto st = vector::MaskedStoreOp::create(rewriter, loc, memRef, zeroIdx,
                                                subMask, val);
        LLVM_DEBUG({
          llvm::dbgs().indent(2) << "row [";
          llvm::interleaveComma(indices, llvm::dbgs());
          llvm::dbgs() << "]: ";
          st->print(llvm::dbgs(), debugPrintingFlags());
          llvm::dbgs() << "\n";
        });
      } else {
        vector::StoreOp::create(rewriter, loc, val, memRef, zeroIdx);
      }
    }

    rewriter.eraseOp(storeOp);
    return success();
  }

  LogicalResult lowerToContiguousRuns(triton::StoreOp storeOp, int64_t run,
                                      ConversionPatternRewriter &rewriter) const {
    auto loc = storeOp.getLoc();
    auto vals = rewriter.getRemappedValue(storeOp.getValue());
    auto vecTy = dyn_cast<VectorType>(vals.getType());
    auto shape = vecTy.getShape();
    auto strides = computeStrides(shape);
    int64_t rowLen = shape.back();
    // bf16 vectors cannot be shuffled without zvfbfmin: move the bits as i16.
    if (vecTy.getElementType().isBF16()) {
      vecTy = VectorType::get(shape, rewriter.getI16Type());
      vals = vector::BitCastOp::create(rewriter, loc, vecTy, vals);
    }
    Type runMemRefTy = MemRefType::get(run, vecTy.getElementType());
    Value mask = storeOp.getMask()
                     ? rewriter.getRemappedValue(storeOp.getMask())
                     : nullptr;
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (int64_t idx = 0; idx < vecTy.getNumElements(); idx += rowLen) {
      auto indices = delinearize(idx, strides);
      SmallVector<int64_t> rowIdx(indices.begin(), indices.end() - 1);
      Value row = vals, rowMask = mask;
      if (shape.size() > 1) {
        row = vector::ExtractOp::create(rewriter, loc, vals, rowIdx);
        if (mask)
          rowMask = vector::ExtractOp::create(rewriter, loc, mask, rowIdx);
      }
      for (int64_t off = 0; off < rowLen; off += run) {
        indices.back() = off;
        auto ptr =
            extractScalarPointer(loc, storeOp.getPtr(), indices, rewriter);
        Value memRef =
            triton::cpu::PtrToMemRefOp::create(rewriter, loc, runMemRefTy, ptr);
        Value val = vector::ExtractStridedSliceOp::create(rewriter, loc, row,
                                                          {off}, {run}, {1});
        if (mask) {
          Value runMask = vector::ExtractStridedSliceOp::create(
              rewriter, loc, rowMask, {off}, {run}, {1});
          vector::MaskedStoreOp::create(rewriter, loc, memRef, zeroIdx, runMask,
                                        val);
        } else {
          vector::StoreOp::create(rewriter, loc, val, memRef, zeroIdx);
        }
      }
    }
    rewriter.eraseOp(storeOp);
    return success();
  }

  LogicalResult lowerToScatter(triton::StoreOp storeOp,
                               ConversionPatternRewriter &rewriter) const {
    auto loc = storeOp.getLoc();
    auto vals = rewriter.getRemappedValue(storeOp.getValue());
    auto vecTy = dyn_cast<VectorType>(vals.getType());
    auto shape = vecTy.getShape();

    auto [basePtr, offset] = getMemoryBaseOffset(storeOp);

    if (!basePtr || !offset)
      return failure();

    auto strides = computeStrides(shape);
    int64_t numElems = vecTy.getNumElements();
    Type memRefTy = MemRefType::get(shape.back(), vecTy.getElementType());
    Value mask = storeOp.getMask()
                     ? rewriter.getRemappedValue(storeOp.getMask())
                     : nullptr;

    for (int64_t idx = 0; idx < numElems; idx += shape.back()) {
      auto indices = delinearize(idx, strides);
      indices.pop_back();

      auto val = vector::ExtractOp::create(rewriter, loc, vals, indices);
      auto indexVec = vector::ExtractOp::create(
          rewriter, loc, rewriter.getRemappedValue(offset), indices);
      Value scatterMask;

      if (mask) {
        scatterMask = vector::ExtractOp::create(rewriter, loc, mask, indices);
      } else {
        // Create a mask with all true values if no mask is provided.
        auto maskType = VectorType::get({shape.back()}, rewriter.getI1Type());
        scatterMask = arith::ConstantOp::create(
            rewriter, loc, maskType, DenseElementsAttr::get(maskType, true));
      }

      auto scatterBase = triton::cpu::PtrToMemRefOp::create(
          rewriter, loc,
          MemRefType::get(vecTy.getShape(), vecTy.getElementType()), basePtr);
      auto scatterIndices = SmallVector<Value>(
          vecTy.getRank(), arith::ConstantIndexOp::create(rewriter, loc, 0));

      vector::ScatterOp::create(rewriter, loc, TypeRange{}, scatterBase,
                                scatterIndices, indexVec, scatterMask, val,
                                IntegerAttr{});
    }

    rewriter.eraseOp(storeOp);
    return success();
  }

  LogicalResult lowerToScalarStores(triton::StoreOp storeOp,
                                    ConversionPatternRewriter &rewriter) const {
    // Scalar stores are not expected.
    assert(isa<RankedTensorType>(storeOp.getValue().getType()));

    auto loc = storeOp.getLoc();
    auto tensorTy = dyn_cast<RankedTensorType>(storeOp.getPtr().getType());

    auto ptrs = rewriter.getRemappedValue(storeOp.getPtr());
    auto mask = storeOp.getMask() ? rewriter.getRemappedValue(storeOp.getMask())
                                  : nullptr;
    auto vals = rewriter.getRemappedValue(storeOp.getValue());
    auto ptrTy = tensorTy.getElementType();
    auto cachePolicy = storeOp.getCachePolicyAttr();

    auto storeOne = [=, &rewriter](ArrayRef<int64_t> indices) {
      Value ptr = vector::ExtractOp::create(rewriter, loc, ptrs, indices);
      ptr = IntToPtrOp::create(rewriter, loc, ptrTy, ptr);
      Value val = vector::ExtractOp::create(rewriter, loc, vals, indices);
      triton::StoreOp::create(rewriter, loc, ptr, val, /*mask=*/Value{},
                              cachePolicy);
    };

    int64_t numElems = tensorTy.getNumElements();
    auto strides = computeStrides(tensorTy.getShape());
    for (auto idx = 0; idx < numElems; ++idx) {
      auto indices = delinearize(idx, strides);
      if (!mask) {
        storeOne(indices);
        continue;
      }
      // Create a conditional block for store if there is a mask.
      auto predicate = vector::ExtractOp::create(rewriter, loc, mask, indices);
      scf::IfOp::create(rewriter, loc, predicate,
                        [&](OpBuilder &builder, Location loc) {
                          storeOne(indices);
                          scf::YieldOp::create(rewriter, loc);
                        });
    }

    rewriter.eraseOp(storeOp);

    return success();
  }
};

struct CpuStoreOpConversion : public MemoryOpConversion<triton::cpu::StoreOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(triton::cpu::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = storeOp.getLoc();
    auto value = rewriter.getRemappedValue(storeOp.getSrc());
    auto memRef = storeOp.getDst();
    auto rank = dyn_cast<MemRefType>(memRef.getType()).getRank();
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    SmallVector<Value> indices(rank, zeroIdx);
    auto vecWrite =
        vector::TransferWriteOp::create(rewriter, loc, value, memRef,
                                        indices); //, inBounds);
    rewriter.replaceOp(storeOp, vecWrite);
    return success();
  }
};

struct CpuLoadOpConversion : public MemoryOpConversion<triton::cpu::LoadOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(triton::cpu::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = loadOp.getLoc();
    auto memRef = loadOp.getSrc();
    auto rank = dyn_cast<MemRefType>(memRef.getType()).getRank();
    auto resTy = dyn_cast<VectorType>(
        getTypeConverter()->convertType(loadOp.getResult().getType()));
    Value zeroIdx = arith::ConstantIndexOp::create(rewriter, loc, 0);
    SmallVector<Value> indices(resTy.getRank(), zeroIdx);
    auto vecRead = vector::TransferReadOp::create(
        rewriter, loc, resTy, memRef, indices,
        arith::getZeroConstant(rewriter, loc, resTy.getElementType()));
    rewriter.replaceOp(loadOp, vecRead);
    return success();
  }
};

struct DescriptorLoadOpConversion
    : public MemoryOpConversion<DescriptorLoadOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(DescriptorLoadOp descLoadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (auto cachePolicy = dyn_cast_if_present<CachePolicyAttr>(
            descLoadOp.getCachePolicyAttr())) {
      if (cachePolicy.getCacheModifier() != CacheModifier::NONE)
        return rewriter.notifyMatchFailure(
            descLoadOp, "Non-default cache modifier not yet supported");
      if (cachePolicy.getEvictionPolicy() != EvictionPolicy::NORMAL)
        return rewriter.notifyMatchFailure(
            descLoadOp, "Non-default eviction policy not yet supported");
    }

    auto makeDescOp = descLoadOp.getDesc().getDefiningOp<MakeTensorDescOp>();
    if (!makeDescOp)
      return rewriter.notifyMatchFailure(
          descLoadOp, "Host-side tensor descriptors are unsupported");

    auto loc = descLoadOp.getLoc();

    auto vectorTy =
        cast<VectorType>(getTypeConverter()->convertType(descLoadOp.getType()));
    auto readVectorTy = vectorTy;

    Value memRef = extractMemRef(makeDescOp, rewriter);
    auto memRefTy = cast<MemRefType>(memRef.getType());

    if (!assumeInBounds && vectorTy.getRank() < memRefTy.getRank()) {
      // Enforce equals ranks, because a ranked-reduced vector.transfer_read
      // doesn't model out-of-bounds checks for the leading/non-vector
      // dimensions.
      SmallVector<int64_t> extShape(memRefTy.getRank(), 1);
      llvm::copy(vectorTy.getShape(),
                 extShape.begin() + (memRefTy.getRank() - vectorTy.getRank()));
      readVectorTy = VectorType::get(extShape, vectorTy.getElementType());
    }

    SmallVector<Value> indices;
    castToIndex(adaptor.getIndices(), indices, rewriter, loc);

    Value paddingVal;
    switch (makeDescOp.getPadding()) {
    case PaddingOption::PAD_ZERO:
      paddingVal = arith::ConstantOp::create(
          rewriter, loc, rewriter.getZeroAttr(vectorTy.getElementType()));
      break;
    case PaddingOption::PAD_NAN: {
      auto elemTy = cast<FloatType>(vectorTy.getElementType());
      paddingVal = arith::ConstantFloatOp::create(
          rewriter, loc, elemTy,
          llvm::APFloat::getNaN(elemTy.getFloatSemantics()));
      break;
    }
    default:
      return rewriter.notifyMatchFailure(
          descLoadOp, "Unsupported padding option in tensor descriptor");
    }

    SmallVector<bool> inBounds(readVectorTy.getRank(), assumeInBounds);
    Value res = vector::TransferReadOp::create(
        rewriter, loc, readVectorTy, memRef, indices, paddingVal, inBounds);
    if (readVectorTy != vectorTy)
      res = vector::ShapeCastOp::create(rewriter, loc, vectorTy, res);

    rewriter.replaceOp(descLoadOp, res);
    return success();
  }
};

struct DescriptorStoreOpConversion
    : public MemoryOpConversion<DescriptorStoreOp> {
  using MemoryOpConversion::MemoryOpConversion;

  LogicalResult
  matchAndRewrite(DescriptorStoreOp descStoreOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto makeDescOp = descStoreOp.getDesc().getDefiningOp<MakeTensorDescOp>();
    if (!makeDescOp)
      return rewriter.notifyMatchFailure(
          descStoreOp, "Host-side tensor descriptors are unsupported");

    auto loc = descStoreOp.getLoc();

    Value vecToStore = adaptor.getSrc();
    Value memRef = extractMemRef(makeDescOp, rewriter);

    auto vectorTy = cast<VectorType>(vecToStore.getType());
    auto memRefTy = cast<MemRefType>(memRef.getType());
    if (vectorTy.getRank() != memRefTy.getRank()) {
      // The frontend doesn't rank-reduce descriptor stores currently, but if it
      // does in the future, we could handle that case similarly to loads.
      return rewriter.notifyMatchFailure(
          descStoreOp, "Rank of the value to store must match rank of the "
                       "memref extracted from the descriptor");
    }

    SmallVector<Value> indices;
    castToIndex(adaptor.getIndices(), indices, rewriter, loc);

    SmallVector<bool> inBounds(vectorTy.getRank(), assumeInBounds);
    rewriter.replaceOpWithNewOp<vector::TransferWriteOp>(
        descStoreOp, vecToStore, memRef, indices, inBounds);

    return success();
  }
};

class MemoryOpConversionTarget : public ConversionTarget {
public:
  explicit MemoryOpConversionTarget(MLIRContext &ctx) : ConversionTarget(ctx) {
    addLegalDialect<vector::VectorDialect>();
    addLegalDialect<arith::ArithDialect>();
    addLegalDialect<scf::SCFDialect>();
    addLegalDialect<memref::MemRefDialect>();
    addLegalDialect<TritonDialect>();
    addLegalDialect<TritonCPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    addIllegalOp<mlir::triton::cpu::StoreOp, mlir::triton::cpu::LoadOp,
                 mlir::triton::DescriptorLoadOp,
                 mlir::triton::DescriptorStoreOp>();

    // Allow only scalar loads and stores.
    addDynamicallyLegalOp<triton::LoadOp>([](triton::LoadOp loadOp) {
      return loadOp.getType().isIntOrIndexOrFloat();
    });
    addDynamicallyLegalOp<triton::StoreOp>([](triton::StoreOp storeOp) {
      return storeOp.getValue().getType().isIntOrIndexOrFloat();
    });
  }
};

struct ConvertMemoryOps
    : public triton::cpu::impl::ConvertMemoryOpsBase<ConvertMemoryOps> {
  ConvertMemoryOps() = default;

  ConvertMemoryOps(bool useGatherScatter, bool assumeInBounds) {
    this->useGatherScatter = useGatherScatter;
    this->assumeInBounds = assumeInBounds;
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    MemoryOpConversionTarget convTarget(*context);
    TritonToTritonCPUTypeConverter pointerConverter;
    RewritePatternSet patterns(context);
    patterns.add<LoadOpConversion, StoreOpConversion, CpuStoreOpConversion,
                 CpuLoadOpConversion, DescriptorLoadOpConversion,
                 DescriptorStoreOpConversion>(axisInfoAnalysis,
                                              pointerConverter, context,
                                              useGatherScatter, assumeInBounds);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }
};

} // anonymous namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertMemoryOps() {
  return std::make_unique<ConvertMemoryOps>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertMemoryOps(bool useGatherScatter, bool assumeInBounds) {
  return std::make_unique<ConvertMemoryOps>(useGatherScatter, assumeInBounds);
}

} // namespace cpu
} // namespace triton
} // namespace mlir
