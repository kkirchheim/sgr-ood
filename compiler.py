import hashlib
import logging
import os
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
    if isinstance(node, QNode):
        yield from _collect_pred_local_arities(node.body, var2dim)
        return


def _all_var_names(node) -> set:
    """Every variable name occurring in the tree, bound or referenced."""
    if isinstance(node, Tree):
        return _all_var_names(node.children[0]) if node.children else set()
    if isinstance(node, Pred):
        return set(node.vars)
    if isinstance(node, BinOp):
        return _all_var_names(node.left) | _all_var_names(node.right)
    if isinstance(node, QNode):
        return {node.var} | _all_var_names(node.body)
    return set()


def _uniquify_bound_vars(node, used):
    """
    Alpha-rename so that every quantifier in the tree binds a distinct name.
    `used` must start with every name in the tree, so a fresh name can never
    be captured by a binder that has not been visited yet.
    """
    if isinstance(node, Tree):
        return _uniquify_bound_vars(node.children[0], used) if node.children else node
    if isinstance(node, QNode):
        v_new = node.var
        if v_new in used:
            k = 2
            while f"{node.var}_{k}" in used:
                k += 1
            v_new = f"{node.var}_{k}"
        used.add(v_new)
        body = node.body if v_new == node.var else _alpha_rename(node.body, node.var, v_new)
        return QNode(node.qtype, v_new, _uniquify_bound_vars(body, used))
    if isinstance(node, BinOp):
        return BinOp(
            node.op,
            _uniquify_bound_vars(node.left, used),
            _uniquify_bound_vars(node.right, used),
        )
    return node


def _bound_vars_in_order(node) -> list:
    """Names bound by quantifiers, in pre-order (unique after uniquification)."""
    if isinstance(node, Tree):
        return _bound_vars_in_order(node.children[0]) if node.children else []
    if isinstance(node, QNode):
        return [node.var] + _bound_vars_in_order(node.body)
    if isinstance(node, BinOp):
        return _bound_vars_in_order(node.left) + _bound_vars_in_order(node.right)
    return []


def _grounded_vars(node, positive=True, under_exists=False) -> list:
    """
    Variables that clausal-form conversion (Richardson & Domingos) turns into
    free, grounded variables: quantifiers that are universal in prenex form --
    `forall` in positive position, `exists` in negative position (antecedent of
    an implication) -- and not inside the scope of an effectively existential
    quantifier, past which they cannot be pulled out. Pre-order, after
    uniquification.
    """
    if isinstance(node, Tree):
        return _grounded_vars(node.children[0], positive, under_exists) if node.children else []
    if isinstance(node, QNode):
        universal = (node.qtype == "forall") == positive
        here = [node.var] if universal and not under_exists else []
        return here + _grounded_vars(node.body, positive, under_exists or not universal)
    if isinstance(node, BinOp):
        left_positive = (not positive) if node.op == "->" else positive
        return _grounded_vars(node.left, left_positive, under_exists) + _grounded_vars(
            node.right, positive, under_exists
        )
    return []


def _leading_universal_vars(node) -> list:
    """Variables of the leading chain of `forall` quantifiers (grounding="leading")."""
    out = []
    while True:
        if isinstance(node, Tree) and node.children:
            node = node.children[0]
        elif isinstance(node, QNode) and node.qtype == "forall":
            out.append(node.var)
            node = node.body
        else:
            return out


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
    grounded: frozenset = frozenset(),
) -> str:
    if isinstance(node, Tree):
        return _expr_to_str_on_U(
            node.children[0], channel_map, cat_val_map, var2dim, grounded
        )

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

        # Place object dims onto their quantifier axes. Padding appends the
        # singletons at the end, so the object dims are still at 1 (and 2).
        # Repo convention: R(x,y) reads U[:, ch, y, x]. The original compiler
        # got there by placing unary predicates on the transposed axes, which
        # only works for two variables; transposing the binary predicate
        # instead gives identical counts there and extends to the extra axes
        # of non-grounded quantifiers.
        if obj_dims_now == 1:
            d = var2dim[node_vars[0]]
            src = 1  # current O position
            if d != src:
                expr = f"{expr}.movedim({src}, {d})"
        else:
            d0 = var2dim[node_vars[1]]
            d1 = var2dim[node_vars[0]]
            if d0 == d1:
                raise ValueError(
                    f"Both variables map to the same axis {d0}: {node_vars!r}"
                )
            src0, src1 = 1, 2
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
        L = _expr_to_str_on_U(node.left, channel_map, cat_val_map, var2dim, grounded)
        R = _expr_to_str_on_U(node.right, channel_map, cat_val_map, var2dim, grounded)
        if node.op == "->":
            return f"((~{L}) | {R})"
        op_map = {"and": "&", "or": "|"}
        return f"({L} {op_map[node.op]} {R})"

    if isinstance(node, QNode):
        body = _expr_to_str_on_U(node.body, channel_map, cat_val_map, var2dim, grounded)
        if node.var in grounded:
            # pulled out into the prefix: its axis stays and is summed at the end
            return body
        # Quantifier that is not grounded: evaluate it over the present objects
        # on its own axis (exists = disjunction, forall = conjunction over the
        # domain); keepdim keeps every other expression at full rank.
        d = var2dim[node.var]
        if node.qtype == "exists":
            return f"(({body}) & _pd({d})).any(dim={d}, keepdim=True)"
        return f"(({body}) | ~_pd({d})).all(dim={d}, keepdim=True)"

    raise ValueError(f"Unexpected AST node: {node!r}")


# ---------------- Clausal semantics (Richardson & Domingos 2006, Sec. 4) ----------------
#
# Opt-in (grounding="clausal"); the default is the formula-level count with leading-prefix
# grounding, see compile_constraint and CLAUDE.md (decisions of 2026-10-31).
#
# Definition 4.1 / Eq. (3) with the grounding procedure of Table 2: the formula is
# converted to conjunctive normal form, every existentially quantified subformula
# being replaced by the disjunction of its groundings over the constants (here: the
# present objects of the scene); each clause is grounded over the variables it
# contains; and "if a formula contains more than one clause, its weight is divided
# equally among the clauses, and a clause's weight is assigned to each of its
# groundings". The statistic returned for a formula F with m clauses C_1..C_m is
#
#     n_F = (1/m) * sum_j (number of true groundings of C_j),
#
# so that w_F * n_F is the formula's contribution to sum_i w_i n_i of Eq. (3).
# Free variables are universally quantified at the outermost level.
#
# Where the paper does not fix the CNF conversion, the mechanical one is used:
# implications are rewritten as disjunctions, negations are pushed to the literals,
# universal quantifiers are moved out of the matrix after renaming every bound
# variable apart (so a universal under an expanded existential gets one variable per
# disjunct), and disjunction is distributed over conjunction without simplification
# (repeated literals or clauses and tautologies are kept).
#
# Enumerating the clauses is exponential in the number of objects, so the counts are
# accumulated per subformula instead, exactly. For a set of clauses whose still-open
# variables (bound further out) are exactly S, four sums are kept: M = number of
# clauses, G = groundings, Uc = false groundings, T = true groundings (G = Uc + T),
# each over the clauses' own already-closed variables and as a tensor over the open
# ones. Conjunction unites clause sets: the sums add, per S. Disjunction joins every
# pair of clauses into one; their closed variables are disjoint after renaming apart,
# so M, G and Uc multiply and T_join = T_l * G_r + Uc_l * T_r, under the key S_l | S_r.
# Closing a universal variable multiplies G by the number of present objects for the
# clauses that contain it and sums their Uc and T over the objects; an existential is
# the disjunction of its copies, one per present object. Only sums and products of
# non-negative numbers occur (no subtraction). Each of the four sums is held as an
# extended float, a mantissa in [0.5, 1) and its own integer power-of-two exponent per
# element, so the expansion of large scenes neither overflows nor underflows, single-
# clause counts below 2**53 stay exact integers, and the final ratio n_F = T / M is
# accurate to a few units in the last place (it is inf only if n_F itself exceeds the
# double range).

_ZERO_EXP = -1e250  # exponent of an exact zero, below every real exponent


def _ast_to_literal(node):
    """Nested tuples of the AST (plain literals, embeddable in generated source)."""
    if isinstance(node, Tree):
        return _ast_to_literal(node.children[0])
    if isinstance(node, Pred):
        return ("pred", str(node.name), tuple(str(v) for v in node.vars),
                None if node.const is None else str(node.const), str(node.op))
    if isinstance(node, BinOp):
        return ("bin", str(node.op), _ast_to_literal(node.left), _ast_to_literal(node.right))
    if isinstance(node, QNode):
        return ("q", str(node.qtype), str(node.var), _ast_to_literal(node.body))
    raise ValueError(f"Unexpected AST node: {node!r}")


def _literal_to_ast(t):
    kind = t[0]
    if kind == "pred":
        return Pred(t[1], list(t[2]), t[3], t[4])
    if kind == "bin":
        return BinOp(t[1], _literal_to_ast(t[2]), _literal_to_ast(t[3]))
    return QNode(t[1], t[2], _literal_to_ast(t[3]))


def _preds(node):
    if isinstance(node, Tree):
        return _preds(node.children[0]) if node.children else []
    if isinstance(node, Pred):
        return [node]
    if isinstance(node, BinOp):
        return _preds(node.left) + _preds(node.right)
    if isinstance(node, QNode):
        return _preds(node.body)
    return []


def evaluate_clausal(spec, U, present):
    """Statistic n_F of a compiled formula (see the section comment), shape (B, 1)."""
    import torch

    tree, channel_map, cat_val_map = spec
    ast = _literal_to_ast(tree)
    for v in sorted(_free_vars(ast)):  # free variables: universal at the outermost level
        ast = QNode("forall", v, ast)
    ast = _uniquify_bound_vars(ast, _all_var_names(ast))
    var2dim = {var: i + 1 for i, var in enumerate(_bound_vars_in_order(ast))}
    n_axes = len(var2dim)
    present = present.to(torch.bool)
    B, O = present.shape
    dt = torch.double
    dev = U.device
    one_shape = (B,) + (1,) * n_axes

    # --- extended floats: (mantissa, exponent), value = mantissa * 2**exponent ---
    def xf(v):
        m, e = torch.frexp(v.to(dt))
        e = e.to(dt)
        return (m, torch.where(m == 0, torch.full_like(e, _ZERO_EXP), e))

    def xmul(a, b):
        m, e = torch.frexp(a[0] * b[0])
        e = e.to(dt) + a[1] + b[1]
        return (m, torch.where(m == 0, torch.full_like(e, _ZERO_EXP), e))

    def xadd(a, b):
        e = torch.maximum(a[1], b[1])
        return xf_shift(a[0] * torch.exp2(a[1] - e) + b[0] * torch.exp2(b[1] - e), e)

    def xf_shift(m, e):
        mm, ee = torch.frexp(m)
        ee = ee.to(dt) + e
        return (mm, torch.where(mm == 0, torch.full_like(ee, _ZERO_EXP), ee))

    def xsum(a, d, mask):
        """sum over axis d of the entries where mask holds"""
        m, e = a
        shape = list(torch.broadcast_shapes(m.shape, e.shape, mask.shape))
        m, e = m.expand(shape), e.expand(shape)
        e = torch.where(mask, e, torch.full_like(e, _ZERO_EXP))
        top = e.amax(dim=d, keepdim=True)
        return xf_shift((torch.where(mask, m, torch.zeros_like(m)) * torch.exp2(e - top)).sum(dim=d, keepdim=True),
                        top)

    def xwhere(c, a, b):
        return (torch.where(c, a[0], b[0]), torch.where(c, a[1], b[1]))

    def xat(a, d, c):
        return tuple(v.narrow(d, c, 1) if v.shape[d] > 1 else v for v in a)

    ONE = xf(torch.ones(one_shape, dtype=dt, device=dev))
    ZERO = xf(torch.zeros(one_shape, dtype=dt, device=dev))
    N_PRESENT = xf(present.to(dt).sum(dim=1).reshape(one_shape))

    def present_on(d):
        s = [B] + [1] * n_axes
        s[d] = O
        return present.reshape(s)

    def literal(pred, positive):
        expr = _expr_to_str_on_U(pred, channel_map, cat_val_map, var2dim)
        val = eval(expr, {"torch": torch, "U": U})
        if not positive:
            val = ~val
        while val.dim() < 1 + n_axes:
            val = val.unsqueeze(-1)
        return val.to(dt)

    def add(acc, s, vals):
        acc[s] = [xadd(a, b) for a, b in zip(acc[s], vals)] if s in acc else list(vals)

    def conj(left, right):
        out = {}
        for s, vals in left.items():
            add(out, s, vals)
        for s, vals in right.items():
            add(out, s, vals)
        return out

    def disj(left, right):
        out = {}
        for sl, (ml, gl, ul, tl) in left.items():
            for sr, (mr, gr, ur, tr) in right.items():
                add(out, sl | sr, [xmul(ml, mr), xmul(gl, gr), xmul(ul, ur),
                                   xadd(xmul(tl, gr), xmul(ul, tr))])
        return out

    def walk(node, positive):
        if isinstance(node, Tree):
            return walk(node.children[0], positive)
        if isinstance(node, Pred):
            s = 0
            for v in node.vars:
                s |= 1 << (var2dim[v] - 1)
            lit = literal(node, positive)
            return {s: [ONE, ONE, xf(1.0 - lit), xf(lit)]}
        if isinstance(node, BinOp):
            if node.op == "->":  # a -> b == (not a) or b; negated: a and (not b)
                left, right = walk(node.left, not positive), walk(node.right, positive)
                is_conj = not positive
            elif node.op in ("and", "or"):
                left, right = walk(node.left, positive), walk(node.right, positive)
                is_conj = (node.op == "and") == positive
            else:
                raise ValueError(f"Unknown connective {node.op!r}")
            return conj(left, right) if is_conj else disj(left, right)
        if isinstance(node, QNode):
            d = var2dim[node.var]
            bit = 1 << (d - 1)
            child = walk(node.body, positive)
            pd = present_on(d)
            if (node.qtype == "forall") == positive:
                # universal: ground the variable over the present objects
                out = {}
                for s, (m, g, u, t) in child.items():
                    if s & bit:
                        add(out, s & ~bit, [m, xmul(g, N_PRESENT), xsum(u, d, pd), xsum(t, d, pd)])
                    else:  # clauses without the variable: constant along its axis
                        add(out, s, [xat(m, d, 0), xat(g, d, 0), xat(u, d, 0), xat(t, d, 0)])
                return out
            # existential: disjunction of its groundings, one copy per present object
            acc = {0: [ONE, ONE, ONE, ZERO]}  # empty disjunction: one false clause
            for c in range(O):
                copy = {}
                for s, vals in child.items():
                    add(copy, s & ~bit, [xat(v, d, c) for v in vals])
                new = disj(acc, copy)
                pc = present[:, c].reshape(one_shape)
                ent = {}
                for s in set(acc) | set(new):
                    a = acc.get(s, [ZERO] * 4)
                    b = new.get(s, [ZERO] * 4)
                    ent[s] = [xwhere(pc, y, x) for x, y in zip(a, b)]
                acc = ent
            return acc
        raise ValueError(f"Unexpected AST node: {node!r}")

    m, _, _, t = walk(ast, True)[0]
    n = (t[0] / m[0]) * torch.exp2(t[1] - m[1])
    return n.reshape(B, 1)


def compile_constraint(
    qnode: Any,
    channel_map: Dict[str, int],
    category_value_map: Dict[str, Dict[str, int]],
    name: str = "constraint",
    normalize: bool = False,
    damln: bool = False,
    grounding: str = "leading",
) -> str:
    """
    Compile to the source of def {name}(U, present) -> (B, 1), over
      U: Tensor[B, C, O, O], present: BoolTensor[B, O].

    `grounding` selects the statistic (see GROUNDINGS and CLAUDE.md):
      "leading"  (default) number of true groundings of the whole formula, Richardson &
                 Domingos (2006) Definition 4.1 / Eq. (3); a grounding assigns present
                 objects to the variables of the leading `forall` chain, every other
                 quantifier is evaluated over the present objects (an existential as the
                 disjunction of its groundings, footnote 1).
      "prenex"   the same, but grounding every variable that is universal in prenex form
                 and outside an existential's scope (polarity rule, `_grounded_vars`).
                 The compiler behind all results up to 2026-10-31; equal to "leading" on
                 every KB formula.
      "clausal"  the clause-level statistic of the paper's Table 2 (clausal form, weight
                 divided equally among the clauses); see the comment above
                 `evaluate_clausal`.
    "counting" (the original sgr-ood compiler) is dispatched by ConstraintCompiler.compile,
    which needs the formula string. normalize / damln are extensions of the
    formula-level count ("leading", "prenex").
    """
    if grounding in ("leading", "prenex"):
        return compile_constraint_formula_level(
            qnode, channel_map, category_value_map, name, normalize=normalize, damln=damln,
            grounding=grounding,
        )
    if grounding != "clausal":
        raise ValueError(f"grounding must be one of {GROUNDINGS} (counting via ConstraintCompiler), got {grounding!r}")
    if normalize or damln:
        raise ValueError("normalize / damln are defined on the formula-level count, not with grounding='clausal'")
    # Validate now, as the lowering would: unknown predicates or constants and
    # arity > 2 raise here rather than when the function is first called.
    names = {v for p in _preds(qnode) for v in p.vars}
    probe = {v: i + 1 for i, v in enumerate(sorted(names))}
    for p in _preds(qnode):
        _expr_to_str_on_U(p, channel_map, category_value_map, probe)
    spec = (
        _ast_to_literal(qnode),
        {str(k): int(v) for k, v in channel_map.items()},
        {str(k): {str(c): int(i) for c, i in v.items()} for k, v in category_value_map.items()},
    )
    # Load this very file, at the content it had when compiling (not whatever "compiler"
    # is first on sys.path, nor a later edit of it), once per process.
    path = os.path.abspath(__file__)
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    key = f"_sgr_clausal_compiler_{digest}"
    return "\n".join([
        f"def {name}(U, present):",
        "    import hashlib, importlib.util, sys",
        f"    mod = sys.modules.get({key!r})",
        "    if mod is None:",
        f"        with open({path!r}, 'rb') as fh:",
        f"            if hashlib.sha256(fh.read()).hexdigest()[:16] != {digest!r}:",
        f"                raise RuntimeError('compiler.py changed since this constraint was compiled: {path}')",
        f"        spec_ = importlib.util.spec_from_file_location({key!r}, {path!r})",
        "        mod = importlib.util.module_from_spec(spec_)",
        "        spec_.loader.exec_module(mod)",
        f"        sys.modules[{key!r}] = mod",
        f"    return mod.evaluate_clausal({spec!r}, U, present)",
    ])


def compile_constraint_formula_level(
    qnode: Any,
    channel_map: Dict[str, int],
    category_value_map: Dict[str, Dict[str, int]],
    name: str = "constraint",
    normalize: bool = False,
    damln: bool = False,
    grounding: str = "leading",
) -> str:
    """
    The formula-level statistic (Definition 4.1 / Eq. (3) of Richardson & Domingos
    2006: n_i is the number of true groundings of the formula F_i, an existential
    being the disjunction of its groundings, footnote 1), for grounding="leading"
    (the leading `forall` chain is grounded; default) or "prenex" (every
    prenex-universal variable outside an existential's scope). Not the clause-level
    count of the paper's Table 2, see `evaluate_clausal`.
    Compile to a PyTorch function body over:
      U: Tensor[B, C, O, O], present: BoolTensor[B, O]
    Returns source of def {name}(U, present) -> (B,1).

    By default the returned statistic is the number of true groundings of
    the whole formula, where a grounding assigns present objects to the
    grounded variables (see above), and every other quantifier is evaluated
    logically (exists as a disjunction, forall as a conjunction over the
    present objects).
    With normalize=True
    it is instead the *fraction* of present groundings that are true
    (count / P**k, where P = #present objects and k = #grounded vars) -- a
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

    # Richardson & Domingos semantics: the grounded variables -- the leading
    # `forall` chain ("leading") or every variable that clausal-form conversion
    # makes free ("prenex", see _grounded_vars) -- get one grounding per
    # assignment of present objects; every other quantifier keeps its logical
    # meaning and is evaluated over the present objects. A formula without
    # grounded variables is a single ground sentence, so its count is in {0, 1}.
    #
    # Unlike the original compiler, which hoisted every quantifier and summed
    # over all of them regardless of type (so an exists counted witnesses).
    # Not modelled: Alchemy splits a formula into several clauses that share
    # its weight; here the groundings of the whole formula are counted.
    qnode = _uniquify_bound_vars(qnode, _all_var_names(qnode))
    if grounding == "leading":
        grounded = _leading_universal_vars(qnode)
    elif grounding == "prenex":
        grounded = _grounded_vars(qnode)
    else:
        raise ValueError(f"formula-level grounding must be 'leading' or 'prenex', got {grounding!r}")
    matrix = qnode

    # One tensor axis (1..V) per bound variable, grounded or not
    var2dim = {var: i + 1 for i, var in enumerate(_bound_vars_in_order(qnode))}
    n_axes = len(var2dim)
    g_dims = tuple(var2dim[v] for v in grounded)

    # Build mask expression; non-grounded axes are reduced to size 1
    mask_expr = _expr_to_str_on_U(
        matrix, channel_map, category_value_map, var2dim, frozenset(grounded)
    )

    # Emit function
    src_lines = [
        f"def {name}(U, present):",
        "    # U: Tensor[B, C, O, O]",
        "    # present: BoolTensor[B, O]",
        "    B, O = present.shape",
        "    def _pd(d):",
        "        # present, broadcast onto object axis d",
        f"        s = [B] + [1] * {n_axes}",
        "        s[d] = O",
        "        return present.reshape(s)",
        f"    mask = {mask_expr}",
    ]

    if g_dims:
        src_lines.append(f"    # Mask out padded slots on the grounded axes {g_dims}")
        src_lines.append(f"    for d in {g_dims}:")
        src_lines.append("        mask = mask & _pd(d)")
        src_lines.append("    counts = mask.to(torch.double)")
        src_lines.append(f"    num = counts.sum(dim={g_dims}).reshape(B, 1)")
        if normalize:
            # naive domain-size normalization: fraction of present groundings
            # that are true, i.e. count / P**k (P = #present objects, k =
            # #grounded vars)
            src_lines.append("    P = present.to(torch.double).sum(dim=1, keepdim=True)")
            src_lines.append(f"    denom = (P ** {len(g_dims)}).clamp(min=1.0)")
            src_lines.append("    return num / denom")
        elif damln:
            # DA-MLN (Mittal et al. 2019): scale by the worst-connected
            # predicate occurrence's connection count P^(V - a_min), with V
            # and the local arities counted over the grounded variables only
            # -- see compile_constraint docstring.
            g_var2dim = {v: var2dim[v] for v in grounded}
            arities = list(_collect_pred_local_arities(matrix, g_var2dim))
            a_min = min(arities) if arities else len(g_dims)
            k_eff = max(len(g_dims) - a_min, 0)
            if k_eff > 0:
                src_lines.append("    P = present.to(torch.double).sum(dim=1, keepdim=True)")
                src_lines.append(f"    denom = (P ** {k_eff}).clamp(min=1.0)")
                src_lines.append("    return num / denom")
            else:
                # a_min == V: every predicate occurrence already uses all
                # grounded variables -- no scaling needed (s=1)
                src_lines.append("    return num")
        else:
            src_lines.append("    return num")
    else:
        # No grounded variable: the formula is one closed sentence
        src_lines.append("    return mask.to(torch.double).reshape(B, 1)")

    return "\n".join(src_lines)


# Statistics a formula can compile to; config key mln.grounding (objective.mln.grounding in
# the search configs). See compile_constraint and CLAUDE.md.
GROUNDINGS = ("leading", "prenex", "clausal", "counting")


class ConstraintCompiler:
    """grounding: the statistic for every compile() of this compiler (see GROUNDINGS);
    "counting" is the original sgr-ood compiler, kept byte-identical in compiler_counting.py."""

    def __init__(self, channel_map, category_value_map, grounding="leading"):
        if grounding not in GROUNDINGS:
            raise ValueError(f"grounding must be one of {GROUNDINGS}, got {grounding!r}")
        self.channel_map = channel_map
        self.category_value_map = category_value_map
        self.grounding = grounding
        self.parser = Lark(grammar, parser="lalr", transformer=ASTMaker())
        self._counting = None

    def compile(self, string, name="constraint", normalize=False, damln=False, grounding=None) -> str:
        grounding = grounding or self.grounding
        if grounding == "counting":
            if self._counting is None:
                # by path, next to this file: "compiler_counting" need not be on sys.path
                import importlib.util
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler_counting.py")
                spec = importlib.util.spec_from_file_location("compiler_counting", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self._counting = mod.ConstraintCompiler(self.channel_map, self.category_value_map)
            return self._counting.compile(string, name=name, normalize=normalize, damln=damln)
        ast_qnode = self.parser.parse(string)
        return compile_constraint(
            ast_qnode,
            self.channel_map,
            self.category_value_map,
            name,
            normalize=normalize,
            damln=damln,
            grounding=grounding,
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
