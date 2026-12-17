#include "OpTypeConversion.h"
#include "TypeConverter.h"

#include "cpu/include/TritonCPUTransforms/OptCommon.h"
#include "cpu/include/TritonToTritonCPU/Passes.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTELEMENTWISEOPS
#include "cpu/include/TritonToTritonCPU/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

class ElementwiseOpConversionTarget : public ConversionTarget {
public:
  explicit ElementwiseOpConversionTarget(MLIRContext &ctx,
                                         TypeConverter &converter)
      : ConversionTarget(ctx) {
    addLegalDialect<vector::VectorDialect>();
    addLegalDialect<TritonDialect>();
    addLegalDialect<TritonCPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    addDynamicallyLegalDialect<arith::ArithDialect>(
        [&](Operation *op) -> std::optional<bool> {
          return converter.isLegal(op);
        });
    addDynamicallyLegalDialect<math::MathDialect>(
        [&](Operation *op) -> std::optional<bool> {
          return converter.isLegal(op);
        });

    addDynamicallyLegalOp<triton::BitcastOp>(
        [](triton::BitcastOp op) { return isa<PointerType>(op.getType()); });
    addIllegalOp<triton::PreciseDivFOp>();
    addIllegalOp<triton::PreciseSqrtOp>();
    addIllegalOp<triton::MulhiUIOp>();
    addIllegalOp<triton::ClampFOp>();
    addIllegalOp<triton::FpToFpOp>();
    addIllegalOp<triton::ExternElementwiseOp>();
    addIllegalOp<triton::cpu::TailMaskOp>();
    addIllegalOp<triton::cpu::BoxMaskOp>();
  }
};

struct ConstantOpConversion : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    assert(isa<RankedTensorType>(op.getType()));
    auto resTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    assert(resTy);
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValueAttr())) {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, resTy,
                                                     denseAttr.reshape(resTy));
    } else {
      llvm_unreachable("Unexpected constant attribute");
    }
    return success();
  }
};

struct MulhiUIOpConversion : public OpConversionPattern<triton::MulhiUIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MulhiUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = rewriter.getRemappedValue(op.getX());
    auto rhs = rewriter.getRemappedValue(op.getY());
    Value res =
        arith::MulUIExtendedOp::create(rewriter, loc, lhs, rhs).getHigh();
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct ClampFOpConversion : public OpConversionPattern<triton::ClampFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ClampFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto val = rewriter.getRemappedValue(op.getX());
    auto minVal = rewriter.getRemappedValue(op.getMin());
    auto maxVal = rewriter.getRemappedValue(op.getMax());
    Value res;
    if (op.getPropagateNanAttr().getValue() == PropagateNan::ALL) {
      res = arith::MaximumFOp::create(rewriter, loc, val, minVal);
      res = arith::MinimumFOp::create(rewriter, loc, res, maxVal);
    } else {
      res = arith::MaxNumFOp::create(rewriter, loc, val, minVal);
      res = arith::MinNumFOp::create(rewriter, loc, res, maxVal);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct FpToFpOpConversion : public OpConversionPattern<triton::FpToFpOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::FpToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto src = rewriter.getRemappedValue(op.getSrc());
    auto srcTy = src.getType();
    auto resTy = getTypeConverter()->convertType(op.getType());
    auto srcElemTy = isa<VectorType>(srcTy)
                         ? cast<VectorType>(srcTy).getElementType()
                         : srcTy;
    auto resElemTy = isa<VectorType>(resTy)
                         ? cast<VectorType>(resTy).getElementType()
                         : resTy;

    unsigned srcElemWidth = srcElemTy.getIntOrFloatBitWidth();
    unsigned resElemWidth = resElemTy.getIntOrFloatBitWidth();
    if (srcElemWidth >= resElemWidth) {
      std::optional<RoundingMode> rounding = op.getRounding();
      assert(rounding && "Rounding mode expected for truncate conversions");
      auto roundingAttr = arith::RoundingModeAttr::get(
          getContext(), *rounding == RoundingMode::RTZ
                            ? arith::RoundingMode::toward_zero
                            : arith::RoundingMode::to_nearest_even);
      if (srcElemWidth > resElemWidth)
        rewriter.replaceOpWithNewOp<arith::TruncFOp>(
            op, resTy, src, roundingAttr, arith::FastMathFlagsAttr{});
      else
        rewriter.replaceOpWithNewOp<arith::ConvertFOp>(
            op, resTy, src, roundingAttr, arith::FastMathFlagsAttr{});

      return success();
    }

    if (srcElemWidth < resElemWidth) {
      rewriter.replaceOpWithNewOp<arith::ExtFOp>(op, resTy, src);
      return success();
    }

    return failure();
  }
};

// triton_cpu.tail_mask (from AnalyzeTailMasks) -> vector.create_mask with
// the same per-dimension bounds, so the tail length stays a scalar operand
// in TTCIR.
struct TailMaskOpConversion
    : public OpConversionPattern<triton::cpu::TailMaskOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::cpu::TailMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto vecTy = cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    SmallVector<Value> bounds;
    for (Value b : adaptor.getBounds())
      bounds.push_back(arith::IndexCastOp::create(
          rewriter, loc, rewriter.getIndexType(), b));
    rewriter.replaceOpWithNewOp<vector::CreateMaskOp>(op, vecTy, bounds);
    return success();
  }
};

// The i32 vector of `vecTy`'s shape whose elements are their index along
// dimension `dim`.
static Value indexAlong(OpBuilder &b, Location loc, VectorType vecTy,
                        int64_t dim) {
  auto i32VecTy = VectorType::get(vecTy.getShape(), b.getI32Type());
  SmallVector<int64_t> strides(vecTy.getRank(), 1);
  for (int64_t d = vecTy.getRank() - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * vecTy.getDimSize(d + 1);
  SmallVector<int32_t> vals;
  for (int64_t i = 0; i < vecTy.getNumElements(); ++i)
    vals.push_back((i / strides[dim]) % vecTy.getDimSize(dim));
  return arith::ConstantOp::create(
      b, loc, i32VecTy, DenseElementsAttr::get(i32VecTy, ArrayRef(vals)));
}

// triton_cpu.box_mask -> AND over d of lo_d <= i_d < hi_d, as vector
// compares against index vectors. Checks that always hold (lo_d = 0,
// hi_d >= size) are left out.
struct BoxMaskOpConversion
    : public OpConversionPattern<triton::cpu::BoxMaskOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::cpu::BoxMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto vecTy = cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    auto i32VecTy = VectorType::get(vecTy.getShape(), rewriter.getI32Type());
    ValueRange bounds = adaptor.getBounds();
    Value res;
    auto conj = [&](Value c) {
      res = res ? arith::AndIOp::create(rewriter, loc, res, c).getResult() : c;
    };
    for (int64_t d = 0; d < vecTy.getRank(); ++d) {
      Value lo = bounds[2 * d], hi = bounds[2 * d + 1];
      auto loC = getConstantIntValue(lo), hiC = getConstantIntValue(hi);
      bool needLo = !loC || *loC > 0;
      bool needHi = !hiC || *hiC < vecTy.getDimSize(d);
      if (!needLo && !needHi)
        continue;
      Value idx = indexAlong(rewriter, loc, vecTy, d);
      if (needLo)
        conj(arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::sge, idx,
            vector::BroadcastOp::create(rewriter, loc, i32VecTy, lo)));
      if (needHi)
        conj(arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::slt, idx,
            vector::BroadcastOp::create(rewriter, loc, i32VecTy, hi)));
    }
    if (!res)
      res = arith::ConstantOp::create(rewriter, loc, vecTy,
                                      DenseElementsAttr::get(vecTy, true));
    rewriter.replaceOp(op, res);
    return success();
  }
};

// arith.select whose (rank-2) condition is a union (arith.ori) of
// triton_cpu.box_mask with constant row lower bounds and column lower bound
// 0, e.g. the causal mask from AnalyzeTailMasks. Every row is then a prefix
// of the columns: row i is on for columns [0, H_i) with
//   H_i = max over the boxes b with lo0_b <= i < hi0_b of hi1_b  (else 0),
// a scalar per row. The mask is one compare of the column index against the
// row-wise H, and is never assembled from per-row i1 pieces.
// (A variant with one shared column mask per box, rows selecting it, cut the
// vector compares from 16 to 4 for the causal mask but was ~2.6% slower on
// the board: the per-row i1 mask work costs more on RVV than it saves.)
struct SelectOfBoxMasksConversion
    : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;
  static bool collect(Value v, SmallVectorImpl<triton::cpu::BoxMaskOp> &out) {
    if (auto box = v.getDefiningOp<triton::cpu::BoxMaskOp>()) {
      out.push_back(box);
      return true;
    }
    if (auto ori = v.getDefiningOp<arith::OrIOp>())
      return collect(ori.getLhs(), out) && collect(ori.getRhs(), out);
    return false;
  }
  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto condTy = dyn_cast<RankedTensorType>(op.getCondition().getType());
    if (!condTy || condTy.getRank() != 2)
      return failure();
    SmallVector<triton::cpu::BoxMaskOp> boxes;
    if (!collect(op.getCondition(), boxes))
      return failure();
    for (auto box : boxes) {
      auto lo0 = getConstantIntValue(box.getBounds()[0]);
      auto lo1 = getConstantIntValue(box.getBounds()[2]);
      if (!lo0 || !lo1 || *lo1 != 0)
        return failure();
    }
    auto loc = op.getLoc();
    auto resTy = cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    int64_t rows = resTy.getDimSize(0);
    auto i32 = rewriter.getI32Type();
    Value zero = arith::ConstantIntOp::create(rewriter, loc, i32, 0);
    SmallVector<Value> rowHi;
    for (int64_t i = 0; i < rows; ++i) {
      Value h = zero;
      Value iC = arith::ConstantIntOp::create(rewriter, loc, i32, i);
      for (auto box : boxes) {
        if (*getConstantIntValue(box.getBounds()[0]) > i)
          continue;
        Value hi0 = box.getBounds()[1], hi1 = box.getBounds()[3];
        Value v = hi1;
        auto hi0C = getConstantIntValue(hi0);
        if (hi0C && *hi0C <= i)
          continue;
        if (!hi0C) {
          Value in = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::slt, iC, hi0);
          v = arith::SelectOp::create(rewriter, loc, in, hi1, zero);
        }
        h = h == zero ? v : arith::MaxSIOp::create(rewriter, loc, h, v);
      }
      rowHi.push_back(h);
    }
    auto colTy = VectorType::get({rows, 1}, i32);
    auto i32VecTy = VectorType::get(resTy.getShape(), i32);
    Value hiCol = vector::FromElementsOp::create(rewriter, loc, colTy, rowHi);
    Value hiVec = vector::BroadcastOp::create(rewriter, loc, i32VecTy, hiCol);
    Value colIdx = indexAlong(rewriter, loc, i32VecTy, 1);
    Value mask = arith::CmpIOp::create(rewriter, loc,
                                       arith::CmpIPredicate::slt, colIdx, hiVec);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(
        op, mask, adaptor.getTrueValue(), adaptor.getFalseValue());
    return success();
  }
};

struct ConvertElementwiseOps
    : public triton::impl::ConvertElementwiseOpsBase<ConvertElementwiseOps> {
  using ConvertElementwiseOpsBase::ConvertElementwiseOpsBase;

  ConvertElementwiseOps() : ConvertElementwiseOpsBase() {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    TritonToTritonCPUTypeConverter typeConverter;
    ElementwiseOpConversionTarget convTarget(*context, typeConverter);
    RewritePatternSet patterns(context);

    patterns.add<ConstantOpConversion>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ExtSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ExtUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ExtFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::TruncIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::TruncFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::SIToFPOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::UIToFPOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::FPToSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::FPToUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::AddFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::AddIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::SubFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::SubIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MulFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MulIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::DivFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::DivSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::DivUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::RemFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::RemSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::RemUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::AndIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::OrIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::XOrIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ShLIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ShRSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::ShRUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::CmpFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::CmpIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::SelectOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MaximumFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MaxNumFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MaxSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MaxUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MinimumFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MinNumFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MinSIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::MinUIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<arith::NegFOp>>(typeConverter, context);

    patterns.add<OpTypeConversion<math::FloorOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CeilOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::FmaOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AbsFOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AbsIOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::ExpOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::Exp2Op>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::ExpM1Op>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::LogOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::Log2Op>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::Log10Op>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::Log1pOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::SinOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::SinhOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CosOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CoshOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::TanOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::TanhOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AcosOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AcoshOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AsinOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AsinhOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AtanOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::AtanhOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::SqrtOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::RsqrtOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::ErfOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CbrtOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::TruncOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::RoundEvenOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::RoundOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CopySignOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CtPopOp>>(typeConverter, context);
    patterns.add<OpTypeConversion<math::CountLeadingZerosOp>>(typeConverter,
                                                              context);
    patterns.add<OpTypeConversion<math::CountTrailingZerosOp>>(typeConverter,
                                                               context);

    patterns.add<OpTypeConversion<triton::BitcastOp, arith::BitcastOp>>(
        typeConverter, context);
    patterns.add<OpTypeConversion<triton::PreciseDivFOp, arith::DivFOp>>(
        typeConverter, context);
    patterns.add<OpTypeConversion<triton::PreciseSqrtOp, math::SqrtOp>>(
        typeConverter, context);
    patterns.add<OpTypeConversion<triton::ExternElementwiseOp,
                                  triton::cpu::ExternElementwiseOp>>(
        typeConverter, context);
    patterns.add<MulhiUIOpConversion>(typeConverter, context);
    patterns.add<ClampFOpConversion>(typeConverter, context);
    patterns.add<FpToFpOpConversion>(typeConverter, context);
    patterns.add<TailMaskOpConversion>(typeConverter, context);
    patterns.add<BoxMaskOpConversion>(typeConverter, context);
    // Before the generic select conversion (higher benefit).
    patterns.add<SelectOfBoxMasksConversion>(typeConverter, context,
                                             /*benefit=*/2);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertElementwiseOps() {
  return std::make_unique<ConvertElementwiseOps>();
}

} // namespace cpu
} // namespace triton
} // namespace mlir
