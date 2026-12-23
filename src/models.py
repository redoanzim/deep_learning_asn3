"""Build ImageNet prediction and feature-extraction models."""
from tensorflow.keras.models import Model


def build_models(model_name, config):
    """Return full ImageNet classifier and pooled convolutional feature model."""
    constructor = config["constructor"]
    size = config["size"]
    classifier = constructor(
        weights="imagenet",
        include_top=True,
        input_shape=(size, size, 3),
    )
    # The pooled final convolutional representation is used as the feature vector.
    feature_backbone = constructor(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(size, size, 3),
    )
    feature_model = Model(
        inputs=feature_backbone.input,
        outputs=feature_backbone.output,
        name=f"{model_name}_global_average_features",
    )
    return classifier, feature_model
