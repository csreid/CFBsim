from tqdm import tqdm
import torch
from pbp_model import PlayByPlayModel

# from pbp_dataloader import create_dataloader
from pbp_dataloader2 import create_dataloader_vectorized as create_dataloader
from torch.nn import BCEWithLogitsLoss, MSELoss, CrossEntropyLoss
from torch.optim import Adam, SGD
from torch.utils.tensorboard import SummaryWriter

#torch.autograd.set_detect_anomaly(True)

writer = SummaryWriter()

train_loader, dataset = create_dataloader(
	csv_path="pbp_data_2024.csv",
	batch_size=16,
	sequence_length=20,
	shuffle=True,
)

model = PlayByPlayModel()

play_loss = CrossEntropyLoss()
scoring_loss = BCEWithLogitsLoss()
yards_loss = MSELoss()
opt = Adam(model.parameters())

print("Training...")
total = 0

ALPHA = 0.01
BETA = 1e-4
GAMMA = 1.0


def kl_loss(mean, logvar):
	kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())

	return kl_loss


for epoch in tqdm(range(5)):
	for idx, batch in tqdm(enumerate(train_loader), total=len(train_loader), leave=False):
		play_type_est, yards_gained_est, mean, logvar = model(
			batch["home_team_ids"], batch["away_team_ids"], batch["game_features"]
		)

		kl_loss_ = kl_loss(mean, logvar)

		losses = [
			GAMMA
			* play_loss(
				torch.flatten(play_type_est, end_dim=1).squeeze(),
				torch.flatten(batch["play_types"], end_dim=1),
			),
			# scoring_loss(
			# torch.flatten(is_scoring_est, end_dim=1).squeeze(),
			# torch.flatten(batch["scoring"], end_dim=1),
			# ),
			ALPHA
			* yards_loss(
				torch.flatten(yards_gained_est, end_dim=1).squeeze(),
				torch.flatten(batch["yards_gained"], end_dim=1),
			),
			BETA * kl_loss_,
		]

		loss = sum(losses)

		for label, lossval in zip(["Play", "Yards", "KL (scaled)"], losses):
			writer.add_scalar(f"Loss/{label}", lossval, total)

		writer.add_scalar("Loss/KL (total)", kl_loss_, total)
		writer.add_scalar("Loss/KL BETA", BETA, total)
		total += 1

		opt.zero_grad()
		loss.backward()
		opt.step()

torch.save(
	{
		"model": model,
		"dataloader": train_loader,
		"ds": dataset,
	},
	"model.pt",
)
