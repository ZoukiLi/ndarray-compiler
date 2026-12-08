#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"

using namespace llvm;
void registerScalarPasses(PassBuilder&);
void registerSquarePass(PassBuilder&);

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {LLVM_PLUGIN_API_VERSION, "factor-passes", LLVM_VERSION_STRING, [](PassBuilder& builder) {
        registerScalarPasses(builder);
        registerSquarePass(builder);
    }};
}
