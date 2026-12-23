"""Project configuration and Keras ImageNet model registry."""
from tensorflow.keras.applications import (
    VGG16, VGG19, ResNet50, ResNet101V2, InceptionV3, Xception,
    MobileNet, MobileNetV2, DenseNet121, EfficientNetB0,
)
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.vgg19 import preprocess_input as vgg19_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.resnet_v2 import preprocess_input as resnetv2_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess
from tensorflow.keras.applications.mobilenet import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# Model-specific input sizes and preprocessing are essential. EfficientNetB0's
# Keras preprocessing function is currently a pass-through because its model
# includes input rescaling internally.
MODEL_CONFIGS = {
    "VGG16":        {"constructor": VGG16,        "size": 224, "preprocess": vgg_preprocess},
    "VGG19":        {"constructor": VGG19,        "size": 224, "preprocess": vgg19_preprocess},
    "ResNet50":     {"constructor": ResNet50,     "size": 224, "preprocess": resnet_preprocess},
    "ResNet101V2":  {"constructor": ResNet101V2,  "size": 224, "preprocess": resnetv2_preprocess},
    "InceptionV3":  {"constructor": InceptionV3,  "size": 299, "preprocess": inception_preprocess},
    "Xception":     {"constructor": Xception,     "size": 299, "preprocess": xception_preprocess},
    "MobileNet":    {"constructor": MobileNet,    "size": 224, "preprocess": mobilenet_preprocess},
    "MobileNetV2":  {"constructor": MobileNetV2,  "size": 224, "preprocess": mobilenetv2_preprocess},
    "DenseNet121":  {"constructor": DenseNet121,  "size": 224, "preprocess": densenet_preprocess},
    "EfficientNetB0":{"constructor": EfficientNetB0,"size": 224, "preprocess": efficientnet_preprocess},
}

CLASS_NAMES = [
    "plastic",
    "paper_cardboard",
    "food_organic",
    "metal_glass",
    "general_nonrecyclable",
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
