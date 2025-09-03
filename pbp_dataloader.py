import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from datetime import datetime


class PlayByPlayDataset(Dataset):
	def __init__(self, csv_path, sequence_length=10, take_only=None):
		"""
		Dataset for play-by-play football data.

		Args:
		    csv_path: Path to the CSV file
		    sequence_length: Number of plays to include in each sequence
		"""
		self.sequence_length = sequence_length

		# Load and preprocess data
		self.df = pd.read_csv(csv_path)
		self.df = self.df.sort_values(["game_id", "drive_number", "play_number"])

		if take_only is not None:
			self.df = self.df[:take_only]

		# Create team name to ID mapping
		all_teams = set(self.df["home"].unique()) | set(self.df["away"].unique())
		self.team_encoder = LabelEncoder()
		self.team_encoder.fit(list(all_teams))

		# Create play type encoder
		self.play_type_encoder = LabelEncoder()
		self.play_type_encoder.fit(self.df["play_type"].dropna())

		# Preprocess features
		self._preprocess_data()

		# Create sequences grouped by game
		self.sequences = self._create_sequences()

	def _preprocess_data(self):
		"""Preprocess the raw data into model-ready format."""

		# Encode teams
		self.df["home_team_id"] = self.team_encoder.transform(self.df["home"])
		self.df["away_team_id"] = self.team_encoder.transform(self.df["away"])
		self.df["offense_team_id"] = self.team_encoder.transform(self.df["offense"])
		self.df["defense_team_id"] = self.team_encoder.transform(self.df["defense"])

		# Create home_has_ball feature (1 if home team has possession, 0 if away)
		self.df["home_has_ball"] = (self.df["offense"] == self.df["home"]).astype(int)

		# Handle scores - use offense_score and defense_score to get home/away scores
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

		# Convert wallclock to minutes since start of day for temporal feature
		self.df["wallclock"] = pd.to_datetime(self.df["wallclock"])
		self.df["wallclock_minutes"] = (
			self.df["wallclock"].dt.hour * 60 + self.df["wallclock"].dt.minute
		)

		# Normalize continuous features
		self.df["wallclock_normalized"] = (
			self.df["wallclock_minutes"] / 1440
		)  # 24 hours

		# Fill missing values
		self.df["down"] = self.df["down"].fillna(0)
		self.df["distance"] = self.df["distance"].fillna(0)
		self.df["yards_gained"] = self.df["yards_gained"].fillna(0)

		# Encode play types for targets
		valid_play_types = self.df["play_type"].dropna()
		self.df["play_type_encoded"] = -1  # Default for missing values
		self.df.loc[valid_play_types.index, "play_type_encoded"] = (
			self.play_type_encoder.transform(valid_play_types)
		)

	def _create_sequences(self):
		sequences = []

		# Group once instead of filtering repeatedly
		grouped = self.df.groupby("game_id")

		for game_id, game_plays in tqdm(grouped):
			# Convert to numpy arrays once per game
			features_array = game_plays[
				[
					"home_has_ball",
					"home_score",
					"away_score",
					"down",
					"distance",
					"yards_to_goal",
				]
			].values

			# Use vectorized operations instead of iterrows()
			for i in range(len(game_plays) - self.sequence_length + 1):
				sequence_features = features_array[i : i + self.sequence_length]

				# Extract targets using iloc slicing instead of row iteration
				sequence_subset = game_plays.iloc[i : i + self.sequence_length]

				targets = [
					{
						"play_type": row["play_type_encoded"],
						"yards_gained": row["yards_gained"],
						"scoring": int(row["scoring"])
						if pd.notna(row["scoring"])
						else 0,
					}
					for row in sequence_subset.to_dict("records")
				]

				sequences.append(
					{
						"home_team_id": game_plays.iloc[0]["home_team_id"],
						"away_team_id": game_plays.iloc[0]["away_team_id"],
						"game_features": sequence_features.astype(np.float32),
						"targets": targets,
						"game_id": game_id,
					}
				)

		return sequences

	def ___create_sequences(self):
		"""Create sequences of plays for each game."""
		sequences = []

		print("Preparing sequences...")
		for game_id in tqdm(self.df["game_id"].unique()):
			game_plays = self.df[self.df["game_id"] == game_id].copy()

			# Create sequences of consecutive plays
			for i in range(len(game_plays) - self.sequence_length + 1):
				sequence_plays = game_plays.iloc[i : i + self.sequence_length]

				# Extract features for the sequence
				features = []
				targets = []

				# Extract team IDs for the sequence (assuming they're consistent within a game)
				home_team_id = sequence_plays.iloc[0]["home_team_id"]
				away_team_id = sequence_plays.iloc[0]["away_team_id"]

				for _, play in sequence_plays.iterrows():
					# Build game feature vector (no team embeddings)
					game_feature_vector = [
						play["home_has_ball"],
						play["home_score"],
						play["away_score"],
						play["down"],
						play["distance"],
						play["yards_to_goal"],
						# play["wallclock_normalized"],
					]

					features.append(game_feature_vector)

					# Target vector
					target_vector = {
						"play_type": play["play_type_encoded"],
						"yards_gained": play["yards_gained"],
						"scoring": int(play["scoring"])
						if pd.notna(play["scoring"])
						else 0,
					}
					targets.append(target_vector)

				sequences.append(
					{
						"home_team_id": home_team_id,
						"away_team_id": away_team_id,
						"game_features": np.array(features, dtype=np.float32),
						"targets": targets,
						"game_id": game_id,
					}
				)

		return sequences

	def __len__(self):
		return len(self.sequences)

	def __getitem__(self, idx):
		sequence = self.sequences[idx]

		# Convert to tensors
		home_team_id = torch.tensor(sequence["home_team_id"], dtype=torch.long)
		away_team_id = torch.tensor(sequence["away_team_id"], dtype=torch.long)
		game_features = torch.tensor(sequence["game_features"], dtype=torch.float32)

		# Extract targets for the sequence
		play_types = torch.tensor(
			[t["play_type"] for t in sequence["targets"]], dtype=torch.long
		)
		yards_gained = torch.tensor(
			[t["yards_gained"] for t in sequence["targets"]], dtype=torch.float32
		)
		scoring = torch.tensor(
			[t["scoring"] for t in sequence["targets"]], dtype=torch.float32
		)

		return {
			"home_team_id": home_team_id,
			"away_team_id": away_team_id,
			"game_features": game_features,
			"play_types": play_types,
			"yards_gained": yards_gained,
			"scoring": scoring,
			"game_id": sequence["game_id"],
		}


def collate_fn(batch):
	"""Custom collate function to handle batching."""
	home_team_ids = torch.stack([item["home_team_id"] for item in batch])
	away_team_ids = torch.stack([item["away_team_id"] for item in batch])
	game_features = torch.stack([item["game_features"] for item in batch])
	play_types = torch.stack([item["play_types"] for item in batch])
	yards_gained = torch.stack([item["yards_gained"] for item in batch])
	scoring = torch.stack([item["scoring"] for item in batch])
	game_ids = [item["game_id"] for item in batch]

	return {
		"home_team_ids": home_team_ids,
		"away_team_ids": away_team_ids,
		"game_features": game_features,
		"play_types": play_types,
		"yards_gained": yards_gained,
		"scoring": scoring,
		"game_ids": game_ids,
	}


def create_dataloader(
	csv_path,
	take_only=None,
	batch_size=32,
	sequence_length=10,
	shuffle=True,
	num_workers=0,
):
	"""
	Create a DataLoader for the play-by-play dataset.

	Args:
	    csv_path: Path to the CSV file
	    batch_size: Batch size for training
	    sequence_length: Number of plays per sequence
	    shuffle: Whether to shuffle the data
	    num_workers: Number of worker processes for data loading

	Returns:
	    DataLoader object
	"""
	dataset = PlayByPlayDataset(csv_path, sequence_length, take_only=take_only)

	dataloader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		collate_fn=collate_fn,
		pin_memory=torch.cuda.is_available(),
	)

	return dataloader, dataset


# Example usage:
if __name__ == "__main__":
	# Create dataloader
	train_loader, dataset = create_dataloader(
		csv_path="sample.csv", batch_size=16, sequence_length=10, shuffle=True
	)

	print(f"Dataset size: {len(dataset)}")
	print(f"Number of teams: {len(dataset.team_encoder.classes_)}")
	print(f"Number of play types: {len(dataset.play_type_encoder.classes_)}")

	# Test a batch
	for batch in train_loader:
		print(f"Home team IDs shape: {batch['home_team_ids'].shape}")
		print(f"Away team IDs shape: {batch['away_team_ids'].shape}")
		print(f"Game features shape: {batch['game_features'].shape}")
		print(f"Play types shape: {batch['play_types'].shape}")
		print(f"Yards gained shape: {batch['yards_gained'].shape}")
		print(f"Scoring shape: {batch['scoring'].shape}")
		break
