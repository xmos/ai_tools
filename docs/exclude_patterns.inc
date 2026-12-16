# The following patterns are to be excluded from the documentation build.
# Paths are relative to the repository root (the sphinx source directory).

**CHANGELOG*
**LICENSE*
README.rst
CONTRIBUTING.md

# Everything outside docs/rst is not part of the user guide
ai_tools
build
docs/_build
examples
integration_tests
python
third_party
xformer
docs/notebooks/README.rst
docs/notebooks/keras_to_xcore.ipynb
docs/notebooks/optimise_for_xcore.ipynb
docs/notebooks/pytorch_to_tflite/mobilenet/pytorch2keras.ipynb
docs/notebooks/pytorch_to_tflite/mobilenet/pytorch_to_tflite.ipynb
docs/notebooks/pytorch_to_tflite/LSTM
docs/notebooks/pytorch_to_tflite/YOLOv8
docs/README.rst
docs/rst/arena_sharing.rst

# Pulled into docs/rst/index.rst via ".. include::", so not built standalone
docs/rst/build-from-source.rst
docs/rst/changelog.rst
docs/rst/faq.rst
docs/rst/flash.rst
docs/rst/flow.rst
docs/rst/operators.rst
docs/rst/options.rst
docs/rst/prepare.rst
docs/rst/pytorch.rst
docs/rst/xcore-ai-coding.rst
docs/rst/pytorch.rst


# Local tooling / virtual environments
.doc_venv
.get_tools
*.venv*
.pytest_cache
.vscode
