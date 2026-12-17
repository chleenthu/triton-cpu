#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "mlir/IR/Builders.h"

#define GET_OP_CLASSES
#include "cpu/include/Dialect/TritonCPU/IR/Ops.cpp.inc"

// enum attribute definitions
#include "cpu/include/Dialect/TritonCPU/IR/OpsEnums.cpp.inc"

namespace mlir::triton::cpu {

LogicalResult TailMaskOp::verify() {
  if (static_cast<int64_t>(getBounds().size()) != getType().getRank())
    return emitOpError("expects one bound per result dimension, got ")
           << getBounds().size() << " bounds for rank " << getType().getRank();
  return success();
}

LogicalResult BoxMaskOp::verify() {
  if (static_cast<int64_t>(getBounds().size()) != 2 * getType().getRank())
    return emitOpError("expects a lower and an upper bound per result "
                       "dimension, got ")
           << getBounds().size() << " bounds for rank " << getType().getRank();
  return success();
}

LogicalResult PrintOp::verify() {
  if (getOperands().size() > 1)
    return emitOpError("expects at most one operand");
  return success();
}

void ExternElementwiseOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (getPure())
    return;
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(),
                       SideEffects::DefaultResource::get());
}

LogicalResult
DotOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                        ValueRange operands, DictionaryAttr attributes,
                        PropertyRef properties, RegionRange regions,
                        SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<VectorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);
  return success();
}

} // namespace mlir::triton::cpu
