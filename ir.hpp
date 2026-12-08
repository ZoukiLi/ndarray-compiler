#pragma once

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace factor {

// 每个值都是当前 Program 中一个节点的下标，同一个节点可以被多个输出使用。
using ValueId = std::size_t;

enum class Op { Input, Constant, Add, Subtract, Multiply, Divide };

// 每个节点产生一列 double。常量在执行时扩展为与输入等长的一列。
struct Node {
    Op op;
    ValueId left = 0;
    ValueId right = 0;
    std::string name;
    double number = 0.0;
};

struct Output {
    std::string name;
    ValueId value;
};

class Program {
public:
    // 前端直接调用这些方法构图。输入名唯一，执行时按名字绑定数据列。
    ValueId input(std::string name) {
        if (name.empty() || std::any_of(nodes_.begin(), nodes_.end(), [&](const Node& node) {
                return node.op == Op::Input && node.name == name;
            })) {
            throw std::invalid_argument("input name must be nonempty and unique");
        }
        nodes_.push_back({Op::Input, 0, 0, std::move(name)});
        return nodes_.size() - 1;
    }

    ValueId constant(double number) {
        nodes_.push_back({Op::Constant, 0, 0, {}, number});
        return nodes_.size() - 1;
    }

    ValueId add(ValueId left, ValueId right) { return binary(Op::Add, left, right); }
    ValueId sub(ValueId left, ValueId right) { return binary(Op::Subtract, left, right); }
    ValueId mul(ValueId left, ValueId right) { return binary(Op::Multiply, left, right); }
    ValueId div(ValueId left, ValueId right) { return binary(Op::Divide, left, right); }

    void output(std::string name, ValueId value) {
        check_value(value);
        if (name.empty() || std::any_of(outputs_.begin(), outputs_.end(), [&](const Output& item) {
                return item.name == name;
            })) {
            throw std::invalid_argument("output name must be nonempty and unique");
        }
        outputs_.push_back({std::move(name), value});
    }

    // 只读查看接口，解释器和以后添加的优化 pass 都可以读取这份 IR。
    std::span<const Node> nodes() const noexcept { return nodes_; }
    std::span<const Output> outputs() const noexcept { return outputs_; }
    void dump(std::ostream& out) const;

private:
    ValueId binary(Op op, ValueId left, ValueId right) {
        check_value(left);
        check_value(right);
        // 操作数必须先创建，追加顺序天然就是拓扑顺序，图中也不会出现环。
        nodes_.push_back({op, left, right, {}, 0.0});
        return nodes_.size() - 1;
    }

    void check_value(ValueId value) const {
        if (value >= nodes_.size()) {
            throw std::out_of_range("value ID is outside this program");
        }
    }

    std::vector<Node> nodes_;
    std::vector<Output> outputs_;
};

// 打印实际保存的节点。重复表达式和常量运算都会原样保留。
inline void Program::dump(std::ostream& out) const {
    for (ValueId id = 0; id < nodes_.size(); ++id) {
        const Node& node = nodes_[id];
        out << '%' << id << " = ";
        switch (node.op) {
        case Op::Input: out << "input " << std::quoted(node.name); break;
        case Op::Constant: out << "constant " << node.number; break;
        case Op::Add: out << "add %" << node.left << " %" << node.right; break;
        case Op::Subtract: out << "sub %" << node.left << " %" << node.right; break;
        case Op::Multiply: out << "mul %" << node.left << " %" << node.right; break;
        case Op::Divide: out << "div %" << node.left << " %" << node.right; break;
        }
        out << '\n';
    }
    for (const Output& item : outputs_) {
        out << "output " << std::quoted(item.name) << " = %" << item.value << '\n';
    }
}

// 输入只借用调用方的数据，调用方保证 interpret 返回前这些列一直有效。
using Inputs = std::unordered_map<std::string, std::span<const double>>;

// 输出拥有自己的数组，返回后不依赖 Program 或输入数组的寿命。
struct Result {
    std::string name;
    std::vector<double> values;
};

inline double evaluate_binary(Op op, double left, double right) {
    switch (op) {
    case Op::Add: return left + right;
    case Op::Subtract: return left - right;
    case Op::Multiply: return left * right;
    case Op::Divide: return left / right;
    default: throw std::logic_error("expected a binary operation");
    }
}

inline std::vector<Result> interpret(const Program& program, const Inputs& inputs,
                                     std::size_t row_count) {
    // 先核对每个输入，所有列必须等长。零行和只有常量的程序也有明确的长度。
    for (const Node& node : program.nodes()) {
        if (node.op == Op::Input) {
            const auto found = inputs.find(node.name);
            if (found == inputs.end()) {
                throw std::invalid_argument("missing input: " + node.name);
            }
            if (found->second.size() != row_count) {
                throw std::invalid_argument("input length mismatch: " + node.name);
            }
        }
    }

    // 基线解释器为每个节点保存一列结果，方便之后观察优化如何减少计算和数组。
    std::vector<std::vector<double>> values;
    values.reserve(program.nodes().size());
    for (const Node& node : program.nodes()) {
        values.emplace_back();
        auto& column = values.back();
        if (node.op == Op::Input) {
            const auto data = inputs.at(node.name);
            column.assign(data.begin(), data.end());
        } else if (node.op == Op::Constant) {
            column.assign(row_count, node.number);
        } else {
            column.resize(row_count);
            const auto& left = values[node.left];
            const auto& right = values[node.right];
            for (std::size_t row = 0; row < row_count; ++row) {
                column[row] = evaluate_binary(node.op, left[row], right[row]);
            }
        }
    }

    // 按声明顺序收集输出，多个输出也可以引用同一个节点。
    std::vector<Result> results;
    results.reserve(program.outputs().size());
    for (const Output& item : program.outputs()) {
        results.push_back({item.name, values[item.value]});
    }
    return results;
}

}  // namespace factor
