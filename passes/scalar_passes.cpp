// 三个可单独交给 opt 的函数级 pass。每个 run 对应一张可观察的 IR 快照。
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/Utils/Local.h"
#include <tuple>

using namespace llvm;

namespace {
// 地址计算常有 i + 0、i * 1。整数恒等式不会改变浮点 NaN 或有符号零。
Value* simplify(BinaryOperator& op) {
    Value* a = op.getOperand(0);
    Value* b = op.getOperand(1);
    if (isa<Constant>(a) && isa<Constant>(b))
        return ConstantFoldInstruction(&op, op.getModule()->getDataLayout());
    if (!op.getType()->isIntegerTy()) return nullptr;
    auto* left = dyn_cast<ConstantInt>(a);
    auto* right = dyn_cast<ConstantInt>(b);
    switch (op.getOpcode()) {
    case Instruction::Add:
        if (left && left->isZero()) return b;
        if (right && right->isZero()) return a;
        break;
    case Instruction::Sub:
        if (right && right->isZero()) return a;
        break;
    case Instruction::Mul:
        if (left && (left->isOne() || left->isZero())) return left->isOne() ? b : a;
        if (right && (right->isOne() || right->isZero())) return right->isOne() ? a : b;
        break;
    }
    return nullptr;
}

struct Fold : PassInfoMixin<Fold> {
    PreservedAnalyses run(Function& fn, FunctionAnalysisManager&) {
        bool changed = false;
        for (auto& block : fn) {
            for (auto& inst : block) {
                auto* op = dyn_cast<BinaryOperator>(&inst);
                if (!op || op->use_empty()) continue;
                if (Value* value = simplify(*op)) {
                    op->replaceAllUsesWith(value);
                    // 替换使用处，保留失去使用者的旧指令，由 lab-dce 统一删除。
                    changed = true;
                }
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

struct LocalCSE : PassInfoMixin<LocalCSE> {
    PreservedAnalyses run(Function& fn, FunctionAnalysisManager&) {
        bool changed = false;
        for (auto& block : fn) {
            // 同一基本块中，较早的指令支配后面的使用点。只缓存无内存副作用的二元运算。
            DenseMap<std::tuple<unsigned, Value*, Value*>, BinaryOperator*> seen;
            for (auto& inst : block) {
                auto* op = dyn_cast<BinaryOperator>(&inst);
                if (!op || op->use_empty()) continue;
                auto key = std::make_tuple(op->getOpcode(), op->getOperand(0), op->getOperand(1));
                auto [pos, inserted] = seen.try_emplace(key, op);
                if (!inserted && op->isIdenticalTo(pos->second)) {
                    op->replaceAllUsesWith(pos->second);
                    changed = true;
                }
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

struct DeadCode : PassInfoMixin<DeadCode> {
    PreservedAnalyses run(Function& fn, FunctionAnalysisManager&) {
        // 删除一个死节点后，它的操作数也可能失去最后一个使用者。
        SmallVector<WeakTrackingVH> dead;
        for (auto& block : fn)
            for (auto& inst : block)
                if (isInstructionTriviallyDead(&inst)) dead.emplace_back(&inst);
        if (dead.empty()) return PreservedAnalyses::all();
        while (!dead.empty()) {
            Value* value = dead.pop_back_val();
            auto* inst = dyn_cast_or_null<Instruction>(value);
            if (!inst || !isInstructionTriviallyDead(inst)) continue;
            for (auto& operand : inst->operands())
                if (isa<Instruction>(operand.get())) dead.emplace_back(operand.get());
            inst->eraseFromParent();
        }
        return PreservedAnalyses::none();
    }
};
}

void registerScalarPasses(PassBuilder& builder) {
    builder.registerPipelineParsingCallback(
        [](StringRef name, FunctionPassManager& passes, ArrayRef<PassBuilder::PipelineElement>) {
            if (name == "lab-fold") passes.addPass(Fold{});
            else if (name == "lab-cse") passes.addPass(LocalCSE{});
            else if (name == "lab-dce") passes.addPass(DeadCode{});
            else return false;
            return true;
        });
}
