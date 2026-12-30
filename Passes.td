#ifndef PERLANE_RETIRE_PASSES
#define PERLANE_RETIRE_PASSES

include "mlir/Pass/PassBase.td"

def NVPerLaneLoopRetirement : Pass<"nv-per-lane-loop-retirement", "mlir::ModuleOp"> {
  let summary = "Let lanes retire independently from divergent while-loops";
  let description = [{
    Rewrites the latch of a while-loop that the whole warp takes together, an
    `nvvm.redux.sync` over a condition of each lane that feeds the conditional
    branch, so that each lane branches on its own condition. Each lane then
    leaves the loop as soon as its condition fails. The lanes that entered
    meet again at an `nvvm.bar.warp.sync` on the `activemask` captured in the
    preheader. A static verifier must prove that the iterations a lane no
    longer runs would have changed nothing (body without effects, single exit,
    live-outs unchanged, condition stable). Otherwise the loop stays as it is,
    and a remark says why.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect", "mlir::NVVM::NVVMDialect"];
}

#endif
