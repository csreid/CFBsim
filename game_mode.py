import torch
from torch.nn import Module, LSTM, Linear, Embedding


class GameModel(Module):
	def __init__(self):
		super().__init__()

		self.team_emb = Embedding(299, 6)
