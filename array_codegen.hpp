#pragma once

#include "array_ir.hpp"

namespace factor::arrays {

class Generator {
public:
    explicit Generator(const ArrayGraph& graph) : graph_(graph) {}

    std::string generate() {
        out_ << "#include <algorithm>\n#include <cstddef>\n#include <cstdint>\n#include <cstring>\n"
             << "#include <bit>\n#include <vector>\n#include <cmath>\n#include <limits>\n"
             << "typedef double input_value __attribute__((aligned(1), may_alias));\n"
             << "static void compute(std::size_t rows";
        // 每个输入是连续数组，但首地址可能不对齐。输出由运行时单独分配。
        for (std::size_t i = 0; i < graph_.layouts.size(); ++i)
            out_ << ", const input_value* __restrict in" << i;
        for (std::size_t i = 0; i < graph_.outputs.size(); ++i) {
            out_ << ", " << type(graph_.outputs[i]) << "* __restrict out" << i;
            destination_.try_emplace(graph_.outputs[i], "out" + std::to_string(i));
        }
        out_ << ") {\n";
        // 先处理归约和窗口。归约循环也可以顺便写出同域的逐元素输出。
        for (auto id : graph_.outputs) boundaries(id);
        emit_outputs();
        for (std::size_t i = 0; i < graph_.outputs.size(); ++i) {
            const auto id = graph_.outputs[i];
            if (buffers_.at(id) != "out" + std::to_string(i))
                line("std::copy_n(" + buffers_.at(id) + ", " + count(graph_.nodes[id].shape) +
                     ", out" + std::to_string(i) + ");");
        }
        out_ << "}\nextern \"C\" void factor_run(std::size_t rows, const void* const* inputs, void* const* outputs) {\n"
             << "    compute(rows";
        for (std::size_t i = 0; i < graph_.layouts.size(); ++i)
            out_ << ", static_cast<const input_value*>(inputs[" << i << "])";
        for (std::size_t i = 0; i < graph_.outputs.size(); ++i)
            out_ << ", static_cast<" << type(graph_.outputs[i]) << "*>(outputs[" << i << "])";
        out_ << ");\n}\n";
        return out_.str();
    }

private:
    std::string type(std::size_t id) const {
        return graph_.nodes[id].boolean ? "unsigned char" : "double";
    }

    void line(const std::string& text) {
        out_ << std::string(indent_ * 4, ' ') << text << '\n';
    }

    std::vector<std::string> open(const Shape& shape) {
        std::vector<std::string> indices;
        for (const auto& extent : shape) {
            std::string index = "i" + std::to_string(serial_++);
            line("for (std::size_t " + index + " = 0; " + index + " < (" + extent +
                 "); ++" + index + ") {");
            ++indent_;
            indices.push_back(index);
        }
        return indices;
    }

    void close(std::size_t loops) {
        for (std::size_t i = 0; i < loops; ++i) {
            --indent_;
            line("}");
        }
    }

    static std::string offset(const Shape& shape, const std::vector<std::string>& indices) {
        std::string result = "0";
        for (std::size_t i = 0; i < shape.size(); ++i)
            result = "(" + result + " * (" + shape[i] + ") + (" + indices[i] + "))";
        return result;
    }

    static std::vector<std::string> project(const Shape& child, const Shape& parent,
                                            const std::vector<std::string>& indices) {
        std::vector<std::string> result;
        for (std::size_t i = 0; i < child.size(); ++i)
            result.push_back(child[i] == "1" ? "0" : indices[i + parent.size() - child.size()]);
        return result;
    }

    // 一个循环迭代中的值只生成一次，缓存键还包含索引，防止广播后误用。
    std::string value(std::size_t id, const std::vector<std::string>& indices, const Shape& domain) {
        const auto& node = graph_.nodes[id];
        const auto position = offset(node.shape, indices);
        if (buffers_.contains(id)) return buffers_[id] + "[" + position + "]";
        std::string key = std::to_string(id) + ":" + position;
        if (cache_.contains(key)) return cache_[key];
        if (node.op == "constant")
            return "std::bit_cast<double>(UINT64_C(0x" + node.attr + "))";
        if (node.op == "bool") return node.attr == "0000000000000000" ? "false" : "true";
        std::string expression;
        if (node.op == "input") {
            expression = "in" + node.attr + "[" + position + "]";
        } else {
            std::vector<std::string> args;
            for (auto arg : node.args)
                args.push_back(value(arg, project(graph_.nodes[arg].shape, node.shape, indices), domain));
            if (node.op == "where")
                expression = "(" + args[0] + " ? " + args[1] + " : " + args[2] + ")";
            else if (node.op == "broadcast") expression = args[0];
            else expression = "(" + args[0] + " " + operators_.at(node.op) + " " + args[1] + ")";
        }
        std::string name = "v" + std::to_string(serial_++);
        line("const auto " + name + " = " + expression + ";");
        cache_[key] = name;
        if (destination_.contains(id) && node.shape == domain) {
            line(destination_[id] + "[" + position + "] = " + name + ";");
            stored_.insert(id);
        }
        return name;
    }

    std::string allocate(std::size_t id) {
        if (destination_.contains(id)) return destination_[id];
        const auto name = "buffer" + std::to_string(id);
        line("std::vector<" + type(id) + "> " + name + "(" + count(graph_.nodes[id].shape) + ");");
        return name + ".data()";
    }

    void finish_stage() {
        for (auto id : stored_) buffers_[id] = destination_.at(id);
        stored_.clear();
        cache_.clear();
    }

    void boundaries(std::size_t id) {
        if (buffers_.contains(id)) return;
        const auto& node = graph_.nodes[id];
        if (node.op == "sum" || node.op == "rolling") materialize(id);
        else for (auto arg : node.args) boundaries(arg);
    }

    void emit_outputs() {
        // 同形状的逐元素输出共用一个循环和局部值缓存，如销售例子的价差。
        for (auto root : graph_.outputs) {
            if (buffers_.contains(root)) continue;
            const auto& shape = graph_.nodes[root].shape;
            std::vector<std::size_t> group;
            for (auto id : graph_.outputs)
                if (!buffers_.contains(id) && graph_.nodes[id].shape == shape &&
                    std::find(group.begin(), group.end(), id) == group.end())
                    group.push_back(id);
            const auto indices = open(shape);
            cache_.clear();
            for (auto id : group) {
                const auto expression = value(id, indices, shape);
                if (!stored_.contains(id))
                    line(destination_.at(id) + "[" + offset(shape, indices) + "] = " + expression + ";");
            }
            close(indices.size());
            finish_stage();
            for (auto id : group) buffers_[id] = destination_.at(id);
        }
    }

    void materialize(std::size_t id) {
        if (buffers_.contains(id)) return;
        const auto& node = graph_.nodes[id];
        for (auto arg : node.args) boundaries(arg);
        if (node.op == "rolling") materialize(node.args[0]);
        const auto output = allocate(id);
        if (node.op == "sum") {
            const auto& source = graph_.nodes[node.args[0]].shape;
            const auto outside = open(node.shape);
            const auto accumulator = "sum" + std::to_string(serial_++);
            line("double " + accumulator + " = 0.0;");
            Shape reduction = node.attr == "all" ? source : Shape{source[std::stoull(node.attr)]};
            const auto inside = open(reduction);
            auto input_indices = inside;
            if (node.attr != "all") {
                input_indices = outside;
                input_indices.insert(input_indices.begin() + std::stoull(node.attr), inside[0]);
            }
            cache_.clear();
            const auto term = value(node.args[0], input_indices, source);
            line(accumulator + " += " + term + ";");
            close(inside.size());
            line(output + "[" + offset(node.shape, outside) + "] = " + accumulator + ";");
            close(outside.size());
        } else if (node.op == "rolling") {
            emit_rolling(id, output);
        } else {
            const auto indices = open(node.shape);
            cache_.clear();
            const auto expression = value(id, indices, node.shape);
            // 普通输出可能还没有被 value 顺便写入，例如直接返回一个常量。
            if (!stored_.contains(id))
                line(output + "[" + offset(node.shape, indices) + "] = " + expression + ";");
            close(indices.size());
        }
        finish_stage();
        buffers_[id] = output;
    }

    void emit_rolling(std::size_t id, const std::string& output) {
        const auto& node = graph_.nodes[id];
        const auto input = buffers_.at(node.args[0]);
        // 单独作用域允许多个窗口使用相同的局部名字。
        line("{");
        ++indent_;
        // 即使其他归约允许重排，补偿公式自身也必须保留计算顺序。
        line("#pragma clang fp reassociate(off)");
        line("long double finite_sum = 0, correction = 0;");
        line("std::size_t nan_count = 0, positive_inf = 0, negative_inf = 0;");
        line("auto update = [&](double x, bool add) {");
        ++indent_;
        line("if (std::isnan(x)) { if (add) ++nan_count; else --nan_count; }");
        line("else if (std::isinf(x)) { auto& n = x > 0 ? positive_inf : negative_inf;"
             " if (add) ++n; else --n; }");
        // 补偿求和保留大值旁边被舍入掉的小项，使大值离开窗口后仍能恢复。
        line("else {");
        ++indent_;
        line("long double change = add ? static_cast<long double>(x) : -static_cast<long double>(x);");
        line("long double next = finite_sum + change;");
        line("correction += std::fabs(finite_sum) >= std::fabs(change)"
             " ? (finite_sum - next) + change : (change - next) + finite_sum;");
        line("finite_sum = next;");
        --indent_;
        line("}");
        --indent_;
        line("};");
        line("for (std::size_t i = 0; i < (" + graph_.nodes[node.args[0]].shape[0] + "); ++i) {");
        ++indent_;
        line("if (i >= " + node.attr + ") update(" + input + "[i - " + node.attr + "], false);");
        line("update(" + input + "[i], true);");
        line("if (i + 1 >= " + node.attr + ") {");
        ++indent_;
        line("double mean = nan_count || (positive_inf && negative_inf)"
             " ? std::numeric_limits<double>::quiet_NaN()"
             " : positive_inf ? std::numeric_limits<double>::infinity()"
             " : negative_inf ? -std::numeric_limits<double>::infinity()"
             " : static_cast<double>((finite_sum + correction) / " + node.attr + ");");
        line(output + "[i + 1 - " + node.attr + "] = mean;");
        --indent_;
        line("}");
        --indent_;
        line("}");
        --indent_;
        line("}");
    }

    const ArrayGraph& graph_;
    std::map<std::size_t, std::string> destination_, buffers_;
    std::map<std::string, std::string> cache_;
    std::set<std::size_t> stored_;
    std::ostringstream out_;
    std::size_t indent_ = 1, serial_ = 0;
};

}  // namespace factor::arrays
