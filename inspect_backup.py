import torch
x = torch.load("./omnivore_features/v2/omnivore_video_swinl/39d087b0-afc2-47d8-ba91-b70dd8fab90e.pt", map_location="cpu")

print("TYPE:", type(x))
print("SHAPE:", x.shape)
print("DTYPE:", x.dtype)