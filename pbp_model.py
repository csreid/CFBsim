import torch
from torch.nn import Module, LSTM, Linear, Embedding, BatchNorm1d
import torch.nn.functional as F

DEFAULT_LATENT_SIZE = 512


class Encoder(Module):
	def __init__(self, hidden_size=512, latent_size=DEFAULT_LATENT_SIZE):
		super().__init__()
		team_emb_size = 32

		self.team_emb = Embedding(299, 32)
		"""
		 Feature vector:
		    2x team embeddings,
		    home_has_ball (1 or 0, just check "home" against "offense"
		    home_score
		    away_score
		    down
		    distance
		    yards_to_goal
		    wallclock
		 Target vector:
		    play_type
		    yards_gained
		    scoring
		"""

		feature_vector_size = (
			team_emb_size * 2  # Team embeddings
			+ 1  # home_has_ball
			+ 1  # home_score
			+ 1  # away_score
			+ 1  # down
			+ 1  # distance
			+ 1  # yards_to_goal
		)

		self.h1 = Linear(feature_vector_size, hidden_size)
		self.h2 = Linear(hidden_size, hidden_size)
		self.rnn = LSTM(hidden_size, hidden_size, batch_first=True)
		self.mean_out = Linear(hidden_size, latent_size)
		self.logvar_out = Linear(hidden_size, latent_size)

	def forward(self, a_idx, b_idx, game_X):
		sequence_length = game_X.shape[1]

		team_a = F.tanh(self.team_emb(a_idx))
		team_b = F.tanh(self.team_emb(b_idx))
		teams_features = (
			torch.cat((team_a, team_b), dim=1)
			.unsqueeze(1)
			.expand(-1, sequence_length, -1)
		)
		features = torch.cat((teams_features, game_X), dim=2)

		h = F.tanh(self.h1(features))
		h = F.tanh(self.h2(h))
		enc, _ = self.rnn(h)

		mean = self.mean_out(enc)
		logvar = self.logvar_out(enc)

		return mean, logvar


class Decoder(Module):
	def __init__(self, latent_size=DEFAULT_LATENT_SIZE):
		super().__init__()
		self.h1 = Linear(latent_size, 512)
		# self.h2 = Linear(512, 512)
		self.play_out = Linear(512, 36)
		self.yards_out = Linear(512, 1)

	def forward(self, X):
		out = F.tanh(self.h1(X))
		# out = F.tanh(self.h2(out))
		play = self.play_out(out)
		yards = self.yards_out(out)

		return play, yards


class PlayByPlayModel(Module):
	def __init__(self):
		super().__init__()

		self.encoder = Encoder()
		self.decoder = Decoder()

	def reparameterize(self, mean, var):
		eps = torch.randn_like(var)
		z = mean + var * eps

		return z

	def forward(self, a_idx, b_idx, game_X):
		mean, logvar = self.encoder(a_idx, b_idx, game_X)
		z = self.reparameterize(mean, torch.exp(0.5 * logvar))
		play, yards = self.decoder(z)

		return play, yards, mean, logvar


if __name__ == "__main__":
	from pbp_dataloader import create_dataloader

	train_loader, dataset = create_dataloader(
		csv_path="sample.csv",
		batch_size=16,
		sequence_length=10,
		shuffle=True,
		take_only=1000,
	)

	model = PlayByPlayModel2()
	batch = next(iter(train_loader))

	out = model(batch["home_team_ids"], batch["away_team_ids"], batch["game_features"])
	print(out)

	print("done!")
