import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from datetime import datetime


class VectorizedPlayByPlayDataset(Dataset):
	def __init__(self, csv_path, sequence_length=10, take_only=None):
		"""
		Fully vectorized dataset for play-by-play football data.
		"""
		self.sequence_length = sequence_length

		# Load and preprocess data
		self.df = pd.read_csv(csv_path)
		self.df = self.df.sort_values(["game_id", "drive_number", "play_number"])

		if take_only is not None:
			self.df = self.df[:take_only]

		# Create encoders
		all_teams = set(self.df["home"].unique()) | set(self.df["away"].unique())
		self.team_encoder = LabelEncoder()
		self.team_encoder.fit(list(all_teams))

		self.play_type_encoder = LabelEncoder()
		self.play_type_encoder.fit(self.df["play_type"].dropna())

		# Preprocess features
		self._preprocess_data()

		# Create sequences using fully vectorized approach
		self.sequences_data = self._create_sequences_vectorized()

	def _preprocess_data(self):
		"""Preprocess the raw data into model-ready format."""
		# Encode teams
		self.df["home_team_id"] = self.team_encoder.transform(self.df["home"])
		self.df["away_team_id"] = self.team_encoder.transform(self.df["away"])
		self.df["offense_team_id"] = self.team_encoder.transform(self.df["offense"])
		self.df["defense_team_id"] = self.team_encoder.transform(self.df["defense"])

		# Create home_has_ball feature
		self.df["home_has_ball"] = (self.df["offense"] == self.df["home"]).astype(int)

		# Handle scores
		self.df["home_score"] = np.where(
			self.df["home_has_ball"] == 1,
			self.df["offense_score"],
			self.df["defense_score"],
		)
		self.df["away_score"] = np.where(
			self.df["home_has_ball"] == 1,
			self.df["defense_score"],
			self.df["offense_score"],
		)

		# Convert wallclock
		self.df["wallclock"] = pd.to_datetime(self.df["wallclock"])
		self.df["wallclock_minutes"] = (
			self.df["wallclock"].dt.hour * 60 + self.df["wallclock"].dt.minute
		)
		self.df["wallclock_normalized"] = self.df["wallclock_minutes"] / 1440

		# Fill missing values
		self.df["down"] = self.df["down"].fillna(0)
		self.df["distance"] = self.df["distance"].fillna(0)
		self.df["yards_gained"] = self.df["yards_gained"].fillna(0)

		# Encode play types
		valid_play_types = self.df["play_type"].dropna()
		self.df["play_type_encoded"] = -1
		self.df.loc[valid_play_types.index, "play_type_encoded"] = (
			self.play_type_encoder.transform(valid_play_types)
		)

	def _create_sequences_vectorized(self):
		"""Create sequences using fully vectorized operations."""
		print("Creating sequences with vectorized approach...")

		# Get game boundaries
		game_ids = self.df["game_id"].values
		game_changes = np.concatenate([[True], game_ids[1:] != game_ids[:-1]])
		game_starts = np.where(game_changes)[0]
		game_ends = np.concatenate([game_starts[1:], [len(game_ids)]])

		# Calculate valid sequence starts for each game
		valid_starts = []
		game_id_for_start = []

		for start_idx, end_idx in zip(game_starts, game_ends):
			game_length = end_idx - start_idx
			if game_length >= self.sequence_length:
				# All valid starting positions in this game
				game_valid_starts = start_idx + np.arange(
					game_length - self.sequence_length + 1
				)
				valid_starts.extend(game_valid_starts)
				# Track which game each sequence belongs to
				game_id_for_start.extend([game_ids[start_idx]] * len(game_valid_starts))

		valid_starts = np.array(valid_starts)
		game_id_for_start = np.array(game_id_for_start)

		print(f"Found {len(valid_starts)} valid sequences")

		# Create all sequence indices at once using broadcasting
		sequence_indices = valid_starts[:, np.newaxis] + np.arange(self.sequence_length)

		# Extract all features at once
		feature_columns = [
			"home_has_ball",
			"home_score",
			"away_score",
			"down",
			"distance",
			"yards_to_goal",
		]

		# Get all feature data as numpy array
		all_features = self.df[feature_columns].values.astype(np.float32)

		# Use advanced indexing to get all sequences at once
		# Shape: (num_sequences, sequence_length, num_features)
		all_game_features = all_features[sequence_indices]

		# Extract target data
		target_columns = ["play_type_encoded", "yards_gained", "scoring"]
		all_targets = self.df[target_columns].values
		all_target_sequences = all_targets[sequence_indices]

		# Handle scoring column (convert NaN to 0)
		scoring_data = all_target_sequences[:, :, 2]  # scoring is 3rd column
		scoring_data = np.nan_to_num(scoring_data, nan=0.0)

		# Get team IDs for each sequence (just take from first play of each sequence)
		home_team_ids = self.df["home_team_id"].values[valid_starts]
		away_team_ids = self.df["away_team_id"].values[valid_starts]

		# Store everything as numpy arrays for fast access
		return {
			"game_features": all_game_features,
			"play_types": all_target_sequences[:, :, 0].astype(
				np.int64
			),  # play_type_encoded
			"yards_gained": all_target_sequences[:, :, 1].astype(np.float32),
			"scoring": scoring_data.astype(np.float32),
			"home_team_ids": home_team_ids.astype(np.int64),
			"away_team_ids": away_team_ids.astype(np.int64),
			"game_ids": game_id_for_start,
		}

	def __len__(self):
		return len(self.sequences_data["home_team_ids"])

	def __getitem__(self, idx):
		return {
			"home_team_id": torch.tensor(
				self.sequences_data["home_team_ids"][idx], dtype=torch.long
			),
			"away_team_id": torch.tensor(
				self.sequences_data["away_team_ids"][idx], dtype=torch.long
			),
			"game_features": torch.tensor(
				self.sequences_data["game_features"][idx], dtype=torch.float32
			),
			"play_types": torch.tensor(
				self.sequences_data["play_types"][idx], dtype=torch.long
			),
			"yards_gained": torch.tensor(
				self.sequences_data["yards_gained"][idx], dtype=torch.float32
			),
			"scoring": torch.tensor(
				self.sequences_data["scoring"][idx], dtype=torch.float32
			),
			"game_id": self.sequences_data["game_ids"][idx],
		}


def collate_fn_vectorized(batch):
	"""Optimized collate function."""
	# Since data is already in the right format, just stack
	return {
		"home_team_ids": torch.stack([item["home_team_id"] for item in batch]),
		"away_team_ids": torch.stack([item["away_team_id"] for item in batch]),
		"game_features": torch.stack([item["game_features"] for item in batch]),
		"play_types": torch.stack([item["play_types"] for item in batch]),
		"yards_gained": torch.stack([item["yards_gained"] for item in batch]),
		"scoring": torch.stack([item["scoring"] for item in batch]),
		"game_ids": [item["game_id"] for item in batch],
	}


def create_dataloader_vectorized(
	csv_path,
	take_only=None,
	batch_size=32,
	sequence_length=10,
	shuffle=True,
	num_workers=0,
):
	"""Create a DataLoader with vectorized dataset."""
	dataset = VectorizedPlayByPlayDataset(
		csv_path, sequence_length, take_only=take_only
	)

	dataloader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		collate_fn=collate_fn_vectorized,
		pin_memory=torch.cuda.is_available(),
	)

	return dataloader, dataset


# Example usage:
if __name__ == "__main__":
	# Test both approaches for comparison
	import time

	# Original approach
	start = time.time()
	train_loader, dataset = create_dataloader(
		csv_path="sample.csv", batch_size=16, sequence_length=10, take_only=1000
	)
	original_time = time.time() - start
	print(f"Original approach: {original_time:.2f} seconds")

	# Vectorized approach
	start = time.time()
	train_loader_vec, dataset_vec = create_dataloader_vectorized(
		csv_path="sample.csv", batch_size=16, sequence_length=10, take_only=1000
	)
	vectorized_time = time.time() - start
	print(f"Vectorized approach: {vectorized_time:.2f} seconds")
	print(f"Speedup: {original_time / vectorized_time:.1f}x")
