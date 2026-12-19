// Lowerings of dot and exp aimed at RVV (experimental, env-gated in
// compiler.py).
//
// ConvertDotToRowLoops: triton_cpu.dot -> loop over rows of the result.
//   The generic lowering (vector.contract, fully unrolled) keeps whole tiles
//   as one LLVM vector: the operands do not fit in 32 vector registers, every
//   A element is broadcast with vrgather and the tiles are spilled. Here A, B
//   and C go to stack buffers once, and each step of an scf.for over the rows
//   keeps only RB accumulator rows in registers:
//     acc[r] = C[m+r, :]
//     for k: b = B[k, :]; acc[r] += A[m+r, k] * b    (vfmacc.vf)
//     C[m+r, :] = acc[r]
//   The result is read back from C.
//
// ExpandMathExp: vector math.exp (f32) -> MLIR's polynomial approximation, so
//   exp stays in vector registers instead of one expf call per lane (there is
//   no vector math library on riscv64).

#include "cpu/include/TritonCPUTransforms/Passes.h"
#include "ConvertDotOp/ConvertDotCommon.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

LogicalResult convertDotToRowLoops(cpu::DotOp op, int64_t rowBlock,
                                   PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  auto aTy = cast<VectorType>(op.getA().getType());
  auto bTy = cast<VectorType>(op.getB().getType());
  auto resTy = cast<VectorType>(op.getType());
  if (aTy.getRank() != 2 || !aTy.getElementType().isFloat() ||
      !bTy.getElementType().isFloat() || !resTy.getElementType().isFloat())
    return failure();
  int64_t M = aTy.getDimSize(0), K = aTy.getDimSize(1),
          N = bTy.getDimSize(1);
  int64_t RB = rowBlock;
  while (RB > 1 && M % RB)
    RB /= 2;

  Type f32 = rewriter.getF32Type();
  Operation *allocaPoint = op;
  while (!isa<triton::FuncOp>(allocaPoint->getParentOp()))
    allocaPoint = allocaPoint->getParentOp();

  MemBuffer aBuf = storeToTmpBuffer(
      loc, maybeCast(loc, op.getA(), f32, rewriter), allocaPoint, rewriter);
  MemBuffer bBuf = storeToTmpBuffer(
      loc, maybeCast(loc, op.getB(), f32, rewriter), allocaPoint, rewriter);
  MemBuffer cBuf = storeToTmpBuffer(
      loc, maybeCast(loc, op.getC(), f32, rewriter), allocaPoint, rewriter);

  auto rowTy = VectorType::get({N}, f32);
  Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value cM = arith::ConstantIndexOp::create(rewriter, loc, M);
  Value cRB = arith::ConstantIndexOp::create(rewriter, loc, RB);
  auto loop = scf::ForOp::create(rewriter, loc, c0, cM, cRB);
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(loop.getBody());
    Value m = loop.getInductionVar();
    SmallVector<Value> rows, acc;
    for (int64_t r = 0; r < RB; ++r) {
      Value row = r ? arith::AddIOp::create(
                          rewriter, loc, m,
                          arith::ConstantIndexOp::create(rewriter, loc, r))
                    : m;
      rows.push_back(row);
      acc.push_back(vector::LoadOp::create(rewriter, loc, rowTy, cBuf.memRef,
                                           ValueRange{row, c0}));
    }
    for (int64_t k = 0; k < K; ++k) {
      Value kIdx = arith::ConstantIndexOp::create(rewriter, loc, k);
      Value b = vector::LoadOp::create(rewriter, loc, rowTy, bBuf.memRef,
                                       ValueRange{kIdx, c0});
      for (int64_t r = 0; r < RB; ++r) {
        Value s = memref::LoadOp::create(rewriter, loc, aBuf.memRef,
                                         ValueRange{rows[r], kIdx});
        Value sv = vector::BroadcastOp::create(rewriter, loc, rowTy, s);
        acc[r] = vector::FMAOp::create(rewriter, loc, b, sv, acc[r]);
      }
    }
    for (int64_t r = 0; r < RB; ++r)
      vector::StoreOp::create(rewriter, loc, acc[r], cBuf.memRef,
                              ValueRange{rows[r], c0});
  }
  auto f32ResTy = resTy.cloneWith(std::nullopt, f32);
  Value res = op_read(f32ResTy, cBuf.memRef, cBuf.indices);
  res = maybeCast(loc, res, resTy.getElementType(), rewriter);
  rewriter.replaceOp(op, res);
  return success();
}

struct ConvertDotToRowLoops
    : public PassWrapper<ConvertDotToRowLoops, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertDotToRowLoops)
  explicit ConvertDotToRowLoops(int64_t rowBlock) : rowBlock(rowBlock) {}
  StringRef getArgument() const final {
    return "triton-cpu-convert-dot-to-row-loops";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect,
                    scf::SCFDialect, vector::VectorDialect>();
  }
  void runOnOperation() override {
    SmallVector<cpu::DotOp> dots;
    getOperation()->walk([&](cpu::DotOp op) { dots.push_back(op); });
    for (cpu::DotOp op : dots) {
      PatternRewriter rewriter(&getContext());
      rewriter.setInsertionPoint(op);
      (void)convertDotToRowLoops(op, rowBlock, rewriter);
    }
  }
  int64_t rowBlock;
};

struct ExpandMathExp
    : public PassWrapper<ExpandMathExp, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandMathExp)
  StringRef getArgument() const final { return "triton-cpu-expand-math-exp"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    vector::VectorDialect>();
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateMathPolynomialApproximationPatterns(
        patterns, [](StringRef name) {
          return name == math::ExpOp::getOperationName() ||
                 name == math::TanhOp::getOperationName();
        });
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>>
createConvertDotToRowLoops(int64_t rowBlock) {
  return std::make_unique<ConvertDotToRowLoops>(rowBlock);
}

std::unique_ptr<OperationPass<ModuleOp>> createExpandMathExp() {
  return std::make_unique<ExpandMathExp>();
}

} // namespace cpu
} // namespace triton
} // namespace mlir
