import numpy as np

from monai.deploy.core import Operator, OperatorSpec


class ClipOperator(Operator):
    """Cap normalized edge intensity before smoothing."""

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        image = op_input.receive("in1")
        op_output.emit(np.clip(image, 0.0, 0.12), "out1")
