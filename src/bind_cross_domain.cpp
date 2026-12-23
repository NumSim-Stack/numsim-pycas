#include "common.h"

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_constant.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace cas = numsim::cas;

namespace {

// Binds {ScalarExpr: float, TensorExpr: flat row-major list} to an evaluator.
template <typename Evaluator>
void set_values(Evaluator &evaluator, py::dict const &values) {
    for (auto &[key, val] : values) {
        if (py::isinstance<ScalarExpr>(key)) {
            evaluator.set_scalar(key.cast<ScalarExpr>(), val.cast<double>());
            continue;
        }
        auto const symbol = key.cast<TensorExpr>();
        auto const flat = val.cast<std::vector<double>>();
        std::shared_ptr<cas::tensor_data_base<double>> data =
            cas::make_tensor_data<double>(symbol.get().dim(), symbol.get().rank());
        std::size_t size = 1;
        for (std::size_t i = 0; i < symbol.get().rank(); ++i)
            size *= symbol.get().dim();
        if (flat.size() != size)
            throw py::value_error("tensor value has the wrong number of entries");
        std::copy(flat.begin(), flat.end(), data->raw_data());
        evaluator.set(symbol, std::move(data));
    }
}

} // namespace

void bind_cross_domain(py::module_ &m,
                       py::class_<ScalarExpr> &scalar_cls,
                       py::class_<TensorExpr> &tensor_cls,
                       py::class_<T2SExpr> &t2s_cls) {
    // ScalarExpr * TensorExpr -> TensorExpr
    scalar_cls.def("__mul__", [](ScalarExpr const &a, TensorExpr const &b) -> TensorExpr {
        return a * b;
    });
    // TensorExpr * ScalarExpr -> TensorExpr
    tensor_cls.def("__mul__", [](TensorExpr const &a, ScalarExpr const &b) -> TensorExpr {
        return a * b;
    });
    // TensorExpr / ScalarExpr -> TensorExpr
    tensor_cls.def("__truediv__", [](TensorExpr const &a, ScalarExpr const &b) -> TensorExpr {
        return a / b;
    });
    // Reflected: TensorExpr.__rmul__(ScalarExpr)
    tensor_cls.def("__rmul__", [](TensorExpr const &a, ScalarExpr const &b) -> TensorExpr {
        return b * a;
    });

    // ScalarExpr + T2SExpr -> T2SExpr
    scalar_cls.def("__add__", [](ScalarExpr const &a, T2SExpr const &b) -> T2SExpr {
        return a + b;
    });
    // T2SExpr + ScalarExpr -> T2SExpr
    t2s_cls.def("__add__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return a + b;
    });
    // ScalarExpr - T2SExpr -> T2SExpr
    scalar_cls.def("__sub__", [](ScalarExpr const &a, T2SExpr const &b) -> T2SExpr {
        return a - b;
    });
    // T2SExpr - ScalarExpr -> T2SExpr
    t2s_cls.def("__sub__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return a - b;
    });

    // ScalarExpr * T2SExpr -> T2SExpr
    scalar_cls.def("__mul__", [](ScalarExpr const &a, T2SExpr const &b) -> T2SExpr {
        return a * b;
    });
    // T2SExpr * ScalarExpr -> T2SExpr
    t2s_cls.def("__mul__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return a * b;
    });
    // T2SExpr / ScalarExpr -> T2SExpr
    t2s_cls.def("__truediv__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return a / b;
    });
    // ScalarExpr / T2SExpr -> T2SExpr
    scalar_cls.def("__truediv__", [](ScalarExpr const &a, T2SExpr const &b) -> T2SExpr {
        return a / b;
    });
    // Reflected: T2SExpr.__rmul__(ScalarExpr)
    t2s_cls.def("__rmul__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return b * a;
    });
    // Reflected: T2SExpr.__radd__(ScalarExpr)
    t2s_cls.def("__radd__", [](T2SExpr const &a, ScalarExpr const &b) -> T2SExpr {
        return b + a;
    });

    // Differentiation: T2SExpr w.r.t. TensorExpr -> TensorExpr
    m.def("diff", [](T2SExpr const &expr, TensorExpr const &wrt) -> TensorExpr {
        return cas::diff(expr, wrt);
    }, py::arg("expr"), py::arg("wrt"),
    "Differentiate a tensor-to-scalar expression with respect to a tensor variable. "
    "Raises RuntimeError if wrt is not a symbol (named variable).");

    // Private: numeric values of tensor and tensor-to-scalar expressions, used
    // by the tests to check derivatives.
    m.def("_evaluate", [](T2SExpr const &expr, py::dict const &values) {
        cas::tensor_to_scalar_evaluator<double> evaluator;
        set_values(evaluator, values);
        return evaluator.apply(expr);
    }, py::arg("expr"), py::arg("values"));
    m.def("_evaluate", [](TensorExpr const &expr, py::dict const &values) {
        cas::tensor_evaluator<double> evaluator;
        set_values(evaluator, values);
        auto const data = evaluator.apply(expr);
        std::size_t size = 1;
        for (std::size_t i = 0; i < data->rank(); ++i)
            size *= data->dim();
        return std::vector<double>(data->raw_data(), data->raw_data() + size);
    }, py::arg("expr"), py::arg("values"));

    // TensorExpr with int/float (via ScalarExpr)
    tensor_cls.def("__mul__", [](TensorExpr const &a, double b) -> TensorExpr {
        return a * cas::make_expression<cas::scalar_constant>(b);
    });
    tensor_cls.def("__mul__", [](TensorExpr const &a, int b) -> TensorExpr {
        return a * cas::make_expression<cas::scalar_constant>(b);
    });
    tensor_cls.def("__rmul__", [](TensorExpr const &a, double b) -> TensorExpr {
        return cas::make_expression<cas::scalar_constant>(b) * a;
    });
    tensor_cls.def("__rmul__", [](TensorExpr const &a, int b) -> TensorExpr {
        return cas::make_expression<cas::scalar_constant>(b) * a;
    });
    tensor_cls.def("__truediv__", [](TensorExpr const &a, double b) -> TensorExpr {
        return a / cas::make_expression<cas::scalar_constant>(b);
    });
    tensor_cls.def("__truediv__", [](TensorExpr const &a, int b) -> TensorExpr {
        return a / cas::make_expression<cas::scalar_constant>(b);
    });
}
