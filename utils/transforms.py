from torchvision import transforms


def get_transform_with_resize(w: int = 384, h: int = 384):
    return transforms.Compose([
        transforms.Resize((w, h)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])