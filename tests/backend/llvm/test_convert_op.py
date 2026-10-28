from typing import Any
from unittest.mock import MagicMock

import pytest
from llvmlite import ir

from xdsl.backend.llvm.convert_op import convert_op
from xdsl.dialects import llvm
from xdsl.dialects.builtin import f32, f64, i32
from xdsl.ir import Block, SSAValue


def test_convert_indirect_call_raises():
    block = Block(arg_types=[i32])
    arg = block.args[0]
    op = llvm.CallOp("dummy_callee", arg, return_type=i32)

    # simulate indirect call
    op.callee = None

    builder = MagicMock()
    val_map: dict[SSAValue, Any] = {arg: MagicMock()}

    with pytest.raises(NotImplementedError, match="Indirect calls not yet implemented"):
        convert_op(op, builder, val_map)


def test_convert_zero():
    op = llvm.ZeroOp.create(result_types=[llvm.LLVMPointerType()])
    val_map: dict[SSAValue, Any] = {}

    convert_op(op, MagicMock(), val_map)

    assert str(val_map[op.res]) == "ptr null"


def test_convert_fptrunc():
    """Check narrowing float casts are emitted as LLVM fptrunc instructions."""
    block = Block(arg_types=[f64])
    arg = block.args[0]
    op = llvm.FPTruncOp(arg, f32)
    module = ir.Module()
    function = ir.Function(
        module, ir.FunctionType(ir.VoidType(), [ir.DoubleType()]), "test_fptrunc"
    )
    builder = ir.IRBuilder(function.append_basic_block())
    input_value = function.args[0]
    val_map: dict[SSAValue, Any] = {arg: input_value}

    convert_op(op, builder, val_map)

    assert val_map[op.result].opname == "fptrunc"
    assert str(val_map[op.result].type) == "float"
