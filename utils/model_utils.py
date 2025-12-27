import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def _create_base_model(pretrained):
    try:
        weights = "DEFAULT" if pretrained else None
        model = fasterrcnn_resnet50_fpn(weights=weights)
    except TypeError:
        model = fasterrcnn_resnet50_fpn(pretrained=pretrained)
    return model


def create_model(num_classes, pretrained=True):
    model = _create_base_model(pretrained)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def save_model(model, path):
    torch.save(model.state_dict(), path)


def load_model(model_path, device, num_classes=3):
    model = create_model(num_classes=num_classes, pretrained=False)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
