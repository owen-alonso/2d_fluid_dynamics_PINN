from model import Model
import torch

def SaveModel(model):
    torch.save(model.state_dict(), "fluid_model.pth")
    print("Model saved")

def LoadModel():
    model = Model()
    model.load_state_dict(
        torch.load("fluid_model.pth", weights_only=True, map_location="cpu")
    )
    print("Model loaded")
    return model