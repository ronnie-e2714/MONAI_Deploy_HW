"""Four-operator MedNIST workflow for MONAI Deploy App SDK 3.5.0."""
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from pathlib import Path

from monai.deploy.conditions import CountCondition
from monai.deploy.core import Application, Operator, OperatorSpec

from inference import DEFAULT_THRESHOLD, MedNISTInference, flag_for_review, load_image, write_result


class LoaderOperator(Operator):
    def __init__(self, fragment, *args, input_path: Path, **kwargs):
        self.input_path = input_path
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.output("image")

    def compute(self, op_input, op_output, context):
        op_output.emit(load_image(self.input_path), "image")


class InferenceOperator(Operator):
    def __init__(self, fragment, *args, model_path: Path, **kwargs):
        self.inference = MedNISTInference(model_path)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.output("prediction")

    def compute(self, op_input, op_output, context):
        name, image = op_input.receive("image")
        op_output.emit(self.inference.predict(name, image), "prediction")


class ConfidenceCheckOperator(Operator):
    def __init__(self, fragment, *args, threshold: float, **kwargs):
        if not 0 <= threshold <= 1:
            raise ValueError("MEDNIST_CONFIDENCE_THRESHOLD must be between 0 and 1")
        self.threshold = threshold
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("prediction")
        spec.output("reviewed_result")

    def compute(self, op_input, op_output, context):
        result = op_input.receive("prediction")
        op_output.emit(flag_for_review(result, self.threshold), "reviewed_result")


class ResultWriterOperator(Operator):
    def __init__(self, fragment, *args, output_path: Path, **kwargs):
        self.output_path = output_path
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("reviewed_result")

    def compute(self, op_input, op_output, context):
        output = write_result(self.output_path, op_input.receive("reviewed_result"))
        logging.info("Wrote MedNIST prediction to %s", output)


class App(Application):
    def compose(self):
        context = Application.init_app_context(self.argv)
        threshold = float(os.environ.get("MEDNIST_CONFIDENCE_THRESHOLD", DEFAULT_THRESHOLD))
        loader = LoaderOperator(self, CountCondition(self, 1), input_path=Path(context.input_path), name="loader")
        inference = InferenceOperator(self, model_path=Path(context.model_path), name="inference")
        check = ConfidenceCheckOperator(self, threshold=threshold, name="confidence_check")
        writer = ResultWriterOperator(self, output_path=Path(context.output_path), name="result_writer")

        self.add_flow(loader, inference, {("image", "image")})
        self.add_flow(inference, check, {("prediction", "prediction")})
        self.add_flow(check, writer, {("reviewed_result", "reviewed_result")})


if __name__ == "__main__":
    App().run()
