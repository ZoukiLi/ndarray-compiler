#pragma once

#include <algorithm>
#include <cstddef>
#include <istream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace factor::arrays {

// 形状中的 rows 是运行时行数，其余轴在这个编译版本中固定。
using Shape = std::vector<std::string>;
struct Node {
    std::string op;
    std::vector<std::size_t> args;
    std::string attr;
    Shape shape;
    bool boolean = false;
};

inline std::string count(const Shape& shape) {
    std::string result = "1";
    for (const auto& extent : shape) result += " * (" + extent + ")";
    return result;
}

inline Shape broadcast(const Shape& left, const Shape& right) {
    Shape result(std::max(left.size(), right.size()), "1");
    for (std::size_t axis = 0; axis < result.size(); ++axis) {
        auto dimension = [&](const Shape& shape) {
            return axis + shape.size() < result.size()
                ? std::string("1") : shape[axis + shape.size() - result.size()];
        };
        const auto a = dimension(left), b = dimension(right);
        if (a != b && a != "1" && b != "1")
            throw std::runtime_error("incompatible broadcast shapes");
        result[axis] = a == "1" ? b : a;
    }
    return result;
}

inline const std::set<std::string> comparisons_{"lt", "le", "gt", "ge", "eq", "ne"};
inline const std::map<std::string, std::string> operators_{
    {"add", "+"}, {"sub", "-"}, {"mul", "*"}, {"div", "/"},
    {"lt", "<"}, {"le", "<="}, {"gt", ">"}, {"ge", ">="}, {"eq", "=="}, {"ne", "!="}};

struct ArrayGraph {
    std::vector<Shape> layouts;
    std::vector<Node> nodes;
    std::vector<std::size_t> outputs;

    void read(std::istream& input) {
        std::string text;
        while (std::getline(input, text)) {
            if (text.empty()) continue;
            std::istringstream record(text);
            std::string op;
            record >> op;
            if (op == "layout") {
                std::size_t slot, rank;
                if (!(record >> slot >> rank) || slot != layouts.size() || rank > 2)
                    throw std::runtime_error("invalid input layout");
                Shape shape(rank);
                for (auto& extent : shape) {
                    if (!(record >> extent)) throw std::runtime_error("missing extent");
                    if (extent == "R") extent = "rows";
                    else if (extent.empty() || extent.find_first_not_of("0123456789") != std::string::npos)
                        throw std::runtime_error("invalid extent");
                }
                layouts.push_back(shape);
                continue;
            }
            if (op == "output") {
                std::size_t id;
                if (!(record >> id) || id >= nodes.size()) throw std::runtime_error("invalid output");
                outputs.push_back(id);
                continue;
            }
            Node node{op, {}, {}, {}, false};
            if (op == "input" || op == "constant" || op == "bool") {
                if (!(record >> node.attr)) throw std::runtime_error("missing attribute");
            } else {
                const int arity = op == "where" ? 3
                    : (op == "sum" || op == "rolling" || op == "broadcast" ? 1 : 2);
                for (int i = 0; i < arity; ++i) {
                    std::size_t arg;
                    if (!(record >> arg) || arg >= nodes.size())
                        throw std::runtime_error("invalid operand");
                    node.args.push_back(arg);
                }
                if ((op == "sum" || op == "rolling") && !(record >> node.attr))
                    throw std::runtime_error("missing reduction attribute");
            }
            infer(node);
            nodes.push_back(node);
        }
        if (outputs.empty()) throw std::runtime_error("expected outputs");
    }

private:
    void infer(Node& node) {
        if (node.op == "input") {
            node.shape = layouts.at(std::stoull(node.attr));
            return;
        }
        if (node.op == "constant" || node.op == "bool") {
            if (node.attr.size() != 16 || node.attr.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::runtime_error("invalid constant bits");
            node.boolean = node.op == "bool";
            return;
        }
        if (node.op == "broadcast") {
            for (const auto& shape : layouts) node.shape = broadcast(node.shape, shape);
            node.boolean = nodes[node.args[0]].boolean;
            return;
        }
        node.shape = nodes[node.args[0]].shape;
        if (node.op == "sum") {
            if (node.attr == "all") node.shape.clear();
            else {
                int axis = std::stoi(node.attr);
                if (axis < 0) axis += static_cast<int>(node.shape.size());
                if (axis < 0 || axis >= static_cast<int>(node.shape.size()))
                    throw std::runtime_error("invalid sum axis");
                node.attr = std::to_string(axis);
                node.shape.erase(node.shape.begin() + axis);
            }
        } else if (node.op == "rolling") {
            const auto window = std::stoull(node.attr);
            if (window == 0 || node.shape.size() != 1)
                throw std::runtime_error("invalid rolling window");
            if (window != 1) {
                const auto n = node.shape[0];
                node.shape[0] = "((" + n + ") >= " + node.attr + " ? (" + n + ") - " +
                                std::to_string(window - 1) + " : 0)";
            }
        } else {
            for (auto arg : node.args) node.shape = broadcast(node.shape, nodes[arg].shape);
            node.boolean = comparisons_.contains(node.op) ||
                           (node.op == "where" && nodes[node.args[1]].boolean);
            if (!operators_.contains(node.op) && node.op != "where")
                throw std::runtime_error("unknown array operation");
        }
    }

};
}  // namespace factor::arrays
