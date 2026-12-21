// Provides visible definitions of the tag_invoke diff overloads.
//
// The numsim-cas static library internally calls diff() recursively
// (e.g. tensor_differentiation.cpp -> diff(sub_expr, arg)).  These
// calls resolve to the forward-declared tag_invoke symbols.  The
// inline definitions in tensor_diff.h / tensor_to_scalar_diff.h
// would normally satisfy them, but pybind11 compiles with
// -fvisibility-inlines-hidden, which hides inline function symbols.
//
// This TU provides non-inline definitions with default visibility
// that the linker can use to satisfy the references.

#include <numsim_cas/core/diff.h>
#include <numsim_cas/tensor/visitors/tensor_differentiation.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h>

// Windows resolves these calls inside _core, including its linked static CAS
// library. Keep the existing undecorated CAS declarations' DLL linkage there;
// only PyInit__core is a required extension export. ELF/Mach-O still need the
// original default visibility for this bridge.
#if defined(_WIN32)
#define NUMSIM_PYCAS_DIFF_EXPORT
#elif defined(__GNUC__) || defined(__clang__)
#define NUMSIM_PYCAS_DIFF_EXPORT __attribute__((visibility("default")))
#else
#define NUMSIM_PYCAS_DIFF_EXPORT
#endif

namespace numsim::cas {

// These match the signatures forward-declared in the differentiation
// headers and defined inline in tensor_diff.h / tensor_to_scalar_diff.h.
// We provide non-inline copies with default visibility.

NUMSIM_PYCAS_DIFF_EXPORT
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &expr,
           expression_holder<tensor_expression> const &arg) {
  tensor_differentiation d(arg);
  return d.apply(expr);
}

NUMSIM_PYCAS_DIFF_EXPORT
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn,
           std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           expression_holder<tensor_expression> const &arg) {
  tensor_to_scalar_differentiation d(arg);
  return d.apply(expr);
}

} // namespace numsim::cas

#undef NUMSIM_PYCAS_DIFF_EXPORT
