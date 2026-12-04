import logging
from typing import Dict, Any, Union

log = logging.getLogger(__name__)

from lark import Lark, Transformer, v_args, Tree

# Grammar: leading and local quantifiers; "=" and "!=" comparisons
grammar = r"""
start       : quantifiers formula

quantifiers : ( quantifier )*            -> quantifiers
quantifier  : "forall" CNAME             -> forall_var
            | "exists" CNAME             -> exists_var

formula       : implication
implication   : disjunction ("->" implication)?
disjunction   : conjunction ("or" conjunction)*
conjunction   : atom ("and" atom)*
atom          : predicate
              | "(" formula ")"
              | qformula

qformula      : quantifiers formula

predicate     : CNAME "(" varlist ")" [comp_op CNAME]
comp_op       : "="    -> op_eq
              | "!="   -> op_ne

varlist       : CNAME ("," CNAME)*

%import common.CNAME
%import common.WS
%ignore WS
"""


# ---------------- AST node classes ----------------
class QNode:
    def __init__(self, qtype, var, body):
        self.qtype, self.var, self.body = qtype, var, body

    def __repr__(self):
        return f"QNode({self.qtype!r}, {self.var!r}, {self.body!r})"


class BinOp:
    def __init__(self, op, left, right):
        self.op, self.left, self.right = op, left, right

    def __repr__(self):
        return f"BinOp({self.op!r}, {self.left!r}, {self.right!r})"


class Pred:
    def __init__(self, name, vars, const=None, op="=="):
        self.name, self.vars, self.const, self.op = name, vars, const, op

    def __repr__(self):
        return f"Pred({self.name!r}, {self.vars!r}, {self.const!r}, {self.op!r})"


# ---------------- Helpers ----------------
def _free_vars(node, bound=None) -> set:
    """Compute free variables with proper scoping."""
    if bound is None:
        bound = set()
    if isinstance(node, Tree):
        return _free_vars(node.children[0], bound) if node.children else set()
    if isinstance(node, Pred):
        return {v for v in node.vars if v not in bound}
    if isinstance(node, BinOp):
        return _free_vars(node.left, bound) | _free_vars(node.right, bound)
    if isinstance(node, QNode):
        return _free_vars(node.body, bound | {node.var})
    return set()


def _alpha_rename(node, old, new):
    """Rename bound variable 'old' to 'new' in predicates, respecting inner re-bindings."""
    if isinstance(node, Tree):
        return _alpha_rename(node.children[0], old, new) if node.children else node
    if isinstance(node, Pred):
        return Pred(
            node.name, [new if v == old else v for v in node.vars], node.const, node.op
        )
    if isinstance(node, BinOp):
        return BinOp(
            node.op,
            _alpha_rename(node.left, old, new),
            _alpha_rename(node.right, old, new),
        )
    if isinstance(node, QNode):
        if node.var == old:
            return QNode(node.qtype, node.var, node.body)  # shadowing stops rename
        return QNode(node.qtype, node.var, _alpha_rename(node.body, old, new))
    return node


def _collect_pred_local_arities(node, var2dim):
    """
    Yield, for each predicate occurrence in a (quantifier-free) formula body,
    its *local arity*: the number of distinct formula-variable dimensions
    (from `var2dim`) it references. `R(x, x)` counts as 1, matching how the
    lowering treats self-relations as an effectively-unary diagonal.

    This is the per-occurrence quantity DA-MLN (Mittal et al., AISTATS 2019)
    uses to compute each formula's "connection vector": a predicate occurrence
    using only `a` of the formula's `V` total quantified variables is involved
    in P^(V - a) groundings per ground atom (P = domain size, here: #present
    objects), since the other `V - a` variables range freely. See
    `compile_constraint(..., damln=True)`.
    """
    if isinstance(node, Tree):
        if node.children:
            yield from _collect_pred_local_arities(node.children[0], var2dim)
        return
    if isinstance(node, Pred):
        dims = {var2dim[v] for v in node.vars if v in var2dim}
        yield len(dims)
        return
    if isinstance(node, BinOp):
        yield from _collect_pred_local_arities(node.left, var2dim)
        yield from _collect_pred_local_arities(node.right, var2dim)
        return


def _hoist_quantifiers_unique(node, used=None):
    """
    Hoist ALL quantifiers from anywhere in the tree, alpha-renaming so each bound var is unique.
    Returns ([(qtype,var), ...], body_without_QNodes).
    """
    if used is None:
        used = set()
    if isinstance(node, Tree):
        return (
            _hoist_quantifiers_unique(node.children[0], used)
            if node.children
            else ([], node)
        )
    if isinstance(node, QNode):
        v = node.var
        v_new = v
        k = 2
        while v_new in used:
            v_new = f"{v}_{k}"
            k += 1
        body = node.body if v_new == v else _alpha_rename(node.body, v, v_new)
        used.add(v_new)
        inner_qs, inner_body = _hoist_quantifiers_unique(body, used)
        return ([(node.qtype, v_new)] + inner_qs, inner_body)
    if isinstance(node, BinOp):
        # separate used-sets for branches, then concatenate
        lq, lbody = _hoist_quantifiers_unique(node.left, set(used))
        rq, rbody = _hoist_quantifiers_unique(node.right, set(used))
        return (lq + rq, BinOp(node.op, lbody, rbody))
    return ([], node)


# ---------------- Transformer ----------------
@v_args(inline=True)
class ASTMaker(Transformer):
    # unwrap formula level to avoid stray Tree('formula',...)
    def formula(self, x):
        return x

    # comparison ops
    def op_eq(self):
        return "=="

    def op_ne(self):
        return "!="

    # quantifiers
    def forall_var(self, var):
        return ("forall", str(var))

    def exists_var(self, var):
        return ("exists", str(var))

    def quantifiers(self, *items):
        return list(items)

    # top-level start: wrap leading quants
    def start(self, quants, body):
        node = body
        for qtype, var in reversed(quants):
            node = QNode(qtype, var, node)
        return node

    # local quantifiers anywhere
    def qformula(self, quants, body):
        node = body
        for qtype, var in reversed(quants):
            node = QNode(qtype, var, node)
        return node

    # connectives
    def implication(self, left, right=None):
        return BinOp("->", left, right) if right else left

    def conjunction(self, first, *rest):
        node = first
        for o in rest:
            node = BinOp("and", node, o)
        return node

    def disjunction(self, first, *rest):
        node = first
        for o in rest:
            node = BinOp("or", node, o)
        return node

    def atom(self, x):
        return x

    def varlist(self, first, *rest):
        return [str(first)] + [str(r) for r in rest]

    def predicate(self, name, vars, op_const=None, const=None):
        if op_const is None:
            return Pred(str(name), list(vars), None, "==")
        return Pred(str(name), list(vars), str(const), str(op_const))


# ---------------- Lowering ----------------
def _expr_to_str_on_U(
    node: Union["Pred", "BinOp", Tree],
    channel_map: Dict[str, int],
    cat_val_map: Dict[str, Dict[str, int]],
    var2dim: Dict[str, int],
) -> str:
    if isinstance(node, Tree):
        return _expr_to_str_on_U(node.children[0], channel_map, cat_val_map, var2dim)

    if isinstance(node, Pred):
        ch = channel_map[node.name]

        # Base tensor and current object-dim count
        if len(node.vars) == 1:
            base = f"U.diagonal(dim1=2, dim2=3)[:,{ch},:]"  # (B,O)
            obj_dims_now = 1
            node_vars = node.vars
        elif len(node.vars) == 2:
            if node.vars[0] == node.vars[1]:
                # R(x,x): take diagonal over object dims -> unary
                base = f"U[:,{ch},:,:].diagonal(dim1=1, dim2=2)"  # (B,O)
                obj_dims_now = 1
                node_vars = [node.vars[0]]
            else:
                base = f"U[:,{ch},:,:]"  # (B,O,O)
                obj_dims_now = 2
                node_vars = node.vars
        else:
            raise ValueError(
                f"Arity > 2 not supported for {node.name} with vars {node.vars!r}"
            )

        # Compare to constant if given; otherwise booleanize base
        if node.const is not None:
            val = cat_val_map[node.name][node.const]
            comp = "==" if node.op == "==" else "!="
            expr = f"({base} {comp} {val})"  # Bool
        else:
            expr = f"({base} != 0)"  # Bool

        # Target rank (batch + max quant axis), pad by appending singleton dims
        target_rank = 1 + max(var2dim.values()) if var2dim else 1 + obj_dims_now
        current_rank = 1 + obj_dims_now
        pad_needed = max(0, target_rank - current_rank)
        if pad_needed:
            expr = expr + ".unsqueeze(-1)" * pad_needed
            current_rank += pad_needed

        # Place object dims onto their quantifier axes
        if obj_dims_now == 1:
            d = var2dim[node_vars[0]]
            src = current_rank - 1  # current O position
            if d != src:
                expr = f"{expr}.movedim({src}, {d})"
        else:
            d0 = var2dim[node_vars[0]]
            d1 = var2dim[node_vars[1]]
            if d0 == d1:
                raise ValueError(
                    f"Both variables map to the same axis {d0}: {node_vars!r}"
                )
            src0, src1 = current_rank - 2, current_rank - 1
            # Build permutation of length current_rank
            perm = [None] * current_rank
            perm[0] = 0  # batch stays
            perm[d0] = src0
            perm[d1] = src1
            remaining_src = [i for i in range(1, current_rank) if i not in (src0, src1)]
            for i, pos in enumerate(
                [p for p in range(current_rank) if perm[p] is None]
            ):
                perm[pos] = remaining_src[i]
            if perm != list(range(current_rank)):
                expr = f"{expr}.permute({', '.join(map(str, perm))})"

        return expr

    if isinstance(node, BinOp):
        L = _expr_to_str_on_U(node.left, channel_map, cat_val_map, var2dim)
        R = _expr_to_str_on_U(node.right, channel_map, cat_val_map, var2dim)
        if node.op == "->":
            return f"((~{L}) | {R})"
        op_map = {"and": "&", "or": "|"}
        return f"({L} {op_map[node.op]} {R})"

    raise ValueError(f"Unexpected AST node: {node!r}")


# ---------------- Compiler ----------------
def compile_constraint(
    qnode: Any,
    channel_map: Dict[str, int],
    category_value_map: Dict[str, Dict[str, int]],
    name: str = "constraint",
    normalize: bool = False,
    damln: bool = False,
) -> str:
    """
    Compile to a PyTorch function body over:
      U: Tensor[B, C, O, O], present: BoolTensor[B, O]
    Returns source of def {name}(U, present) -> (B,1).

    By default the returned statistic is the canonical MLN one: the number of
    true groundings of the formula (sum over object axes). With normalize=True
    it is instead the *fraction* of present groundings that are true
    (count / P**k, where P = #present objects and k = #quantified vars) -- a
    naive full normalization that empirically over-dilutes implications (see
    experiments/2026-06-22 rotated-celeb-a notes).

    With damln=True, applies the actual re-parameterization from Mittal et al.
    (AISTATS 2019) "Domain-Size Aware Markov Logic Networks": each formula is
    scaled by s = P^(V - a_min), where V = #quantified variables and a_min is
    the *smallest* local arity among the formula's predicate occurrences (the
    occurrence with the most "connections", i.e. the one appearing in the most
    groundings per ground atom -- see `_collect_pred_local_arities`). Unlike
    the naive P^V normalization, this only scales down as much as the
    worst-connected predicate actually requires: a formula where every
    predicate already uses all V variables (a_min == V) gets no scaling at
    all (s=1), while a formula mixing unary and relational literals is scaled
    by the unary literal's connection count (P^(V-1), not P^V).
    """
    # Validate free vars with proper scoping
    fv = _free_vars(qnode)
    if fv:
        raise ValueError(
            f"Unquantified free variables: {', '.join(sorted(fv))}. "
            f"Quantify them with 'forall' or 'exists'."
        )

    # Hoist quantifiers with alpha-renaming to ensure unique variable names
    quants, node = _hoist_quantifiers_unique(qnode)

    # Map variables to tensor dims (1..)
    var2dim = {var: i + 1 for i, (_, var) in enumerate(quants)}
    dims = sorted(var2dim.values())

    # Build mask expression
    mask_expr = _expr_to_str_on_U(node, channel_map, category_value_map, var2dim)

    # Emit function
    src_lines = [
        f"def {name}(U, present):",
        "    # U: Tensor[B, C, O, O]",
        "    # present: BoolTensor[B, O]",
        f"    mask = {mask_expr}  # BoolTensor of shape (B, "
        + ", ".join(["O"] * len(dims))
        + ")",
    ]

    if len(dims) == 1:
        src_lines.append("    # Unary predicate: simple mask over present")
        src_lines.append("    mask = mask & present")
        sum_axes = (1,)
    elif len(dims) >= 2:
        src_lines.append(f"    # Mask out padded slots on axes {dims}")
        src_lines.append(f"    for d in {dims}:")
        src_lines.append("        mask = mask & present.unsqueeze(d)")
        sum_axes = tuple(dims)
    else:
        sum_axes = ()  # no quantified object axes

    src_lines.append("    counts = mask.to(torch.double)")
    if sum_axes:
        if normalize:
            # naive domain-size normalization: fraction of present groundings
            # that are true, i.e. count / P**k (P = #present objects, k =
            # #quantified vars)
            src_lines.append(f"    num = counts.sum(dim={sum_axes})")
            src_lines.append("    P = present.to(torch.double).sum(dim=1)")
            src_lines.append(f"    denom = (P ** {len(dims)}).clamp(min=1.0)")
            src_lines.append("    return (num / denom).unsqueeze(1)")
        elif damln:
            # DA-MLN (Mittal et al. 2019): scale by the worst-connected
            # predicate occurrence's connection count P^(V - a_min), not the
            # full P^V -- see compile_constraint docstring.
            arities = list(_collect_pred_local_arities(node, var2dim))
            a_min = min(arities) if arities else len(dims)
            k_eff = max(len(dims) - a_min, 0)
            src_lines.append(f"    num = counts.sum(dim={sum_axes})")
            if k_eff > 0:
                src_lines.append("    P = present.to(torch.double).sum(dim=1)")
                src_lines.append(f"    denom = (P ** {k_eff}).clamp(min=1.0)")
                src_lines.append("    return (num / denom).unsqueeze(1)")
            else:
                # a_min == V: every predicate occurrence already uses all
                # quantified variables -- no scaling needed (s=1)
                src_lines.append("    return num.unsqueeze(1)")
        else:
            src_lines.append(f"    return counts.sum(dim={sum_axes}).unsqueeze(1)")
    else:
        src_lines.append(
            "    return counts.mean().expand(mask.shape[0], 1)  # degenerate case"
        )

    return "\n".join(src_lines)


class ConstraintCompiler:
    def __init__(self, channel_map, category_value_map):
        self.channel_map = channel_map
        self.category_value_map = category_value_map
        self.parser = Lark(grammar, parser="lalr", transformer=ASTMaker())

    def compile(self, string, name="constraint", normalize=False, damln=False) -> str:
        ast_qnode = self.parser.parse(string)
        return compile_constraint(
            ast_qnode,
            self.channel_map,
            self.category_value_map,
            name,
            normalize=normalize,
            damln=damln,
        )


# ---------------- Minimal tests ----------------
if __name__ == "__main__":
    import torch

    channel_map = {
        "label": 0,
        "relation_position": 1,
        "containment": 2,
    }
    category_value_map = {
        "label": {"a_bird": 0, "a_wing": 1, "underparts": 2, "a_head": 3},
        "relation_position": {"left": 0, "right": 1, "above": 2},
        "containment": {"inside": 0, "outside": 1},
    }

    cc = ConstraintCompiler(channel_map, category_value_map)

    tests = [
        ("c1", "forall x label(x) = a_bird -> exists y relation_position(x,y) = left"),
        (
            "c2",
            "forall x label(x) = a_bird -> (exists y relation_position(y,x) = right and label(y) = a_wing)",
        ),
        ("c3", "exists x label(x) = a_wing or exists x label(x) = underparts"),
        (
            "c4",
            "forall x label(x) = a_bird -> exists y containment(x,y) = inside and label(y) = underparts",
        ),
    ]

    B, C, O = 2, len(channel_map), 5
    U = torch.zeros(B, C, O, O, dtype=torch.long)
    present = torch.ones(B, O, dtype=torch.bool)

    for name, s in tests:
        print(f"\nCompiling: {s}")
        try:
            src = cc.compile(s, name=name)
            print(f"Generated {name}():\n{src}")
            scope = {"torch": torch}
            exec(src, scope, scope)
            fn = scope[name]
            out = fn(U, present)
            assert out.shape == (B, 1), f"Unexpected shape {out.shape} for {name}"
            print(f"{name} OK. Output shape: {out.shape}")
        except Exception as e:
            print(f"{name} ERROR: {e}")


if __name__ == "__main__":
    # Minimal channels and categories
    channel_map = {
        "label": 0,
        "relation_position": 1,
    }
    category_value_map = {
        "label": {"a_bird": 0, "a_wing": 1, "a_head": 2},
        "relation_position": {"left": 0, "right": 1, "above": 2},
    }

    cc = ConstraintCompiler(channel_map, category_value_map)

    tests = [
        # Local quantifier on RHS
        ("c1", "forall x label(x) = a_bird -> label(x) = a_bird or label(x) = a_wing"),
        # Mixed binary + conjunction and local quantifier group
        (
            "c2",
            "forall x label(x) = a_bird -> (exists y relation_position(y,x) = right or label(y) = a_wing)",
        ),
    ]

    import torch

    # Tiny dummy tensors
    B, C, O = 2, len(channel_map), 3
    U = torch.zeros(B, C, O, O, dtype=torch.long)
    present = torch.ones(B, O, dtype=torch.bool)

    for name, s in tests:
        print(f"\nCompiling: {s}")
        try:
            src = cc.compile(s, name=name)
            print(f"Generated {name}():\n{src}")

            # Exec and run to verify shape and no broadcast blowup
            scope = {"torch": torch}
            exec(src, scope, scope)
            fn = scope[name]
            out = fn(U, present)
            assert out.shape == (B, 1), f"Unexpected shape {out.shape} for {name}"
            print(f"{name} OK. Output shape: {out.shape}")
        except Exception as e:
            print(f"{name} ERROR: {e}")
