import os


def resolve_model_paths(project_dir):
    models_dir = os.path.join(project_dir, "models")
    return (
        os.environ.get(
            "STREESHIELD_BASIC_CNN_MODEL",
            os.path.join(models_dir, "trained_basic_cnn.keras"),
        ),
        os.environ.get(
            "STREESHIELD_CNN3D_MODEL",
            os.path.join(models_dir, "trained_3d_cnn.keras"),
        ),
    )


def load_model_artifact(
    model_path,
    expected_input_shape,
    expected_output_shape,
    model_loader,
):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    model = model_loader(model_path, compile=False)
    if tuple(model.input_shape) != tuple(expected_input_shape):
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )
    if tuple(model.output_shape) != tuple(expected_output_shape):
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}"
        )
    return model
