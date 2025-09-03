import torch
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Play type mapping from your dataset
PLAY_TYPES = [
	"Blocked Field Goal",
	"Blocked Field Goal Touchdown",
	"Blocked Punt",
	"Blocked Punt Touchdown",
	"Defensive 2pt Conversion",
	"End Period",
	"End of Game",
	"End of Half",
	"End of Regulation",
	"Field Goal Good",
	"Field Goal Missed",
	"Fumble Recovery (Opponent)",
	"Fumble Recovery (Own)",
	"Fumble Return Touchdown",
	"Interception",
	"Interception Return Touchdown",
	"Kickoff",
	"Kickoff Return (Offense)",
	"Kickoff Return Touchdown",
	"Missed Field Goal Return",
	"Pass Incompletion",
	"Pass Interception Return",
	"Pass Reception",
	"Passing Touchdown",
	"Penalty",
	"Punt",
	"Punt Return Touchdown",
	"Rush",
	"Rushing Touchdown",
	"Sack",
	"Safety",
	"Timeout",
	"Two Point Pass",
	"Two Point Rush",
	"Uncategorized",
	"placeholder",
]


def create_team_mapping_from_csv(csv_path):
	"""Create team name to ID mapping using LabelEncoder like in your training."""
	import pandas as pd
	from sklearn.preprocessing import LabelEncoder

	df = pd.read_csv(csv_path)
	all_teams = pd.concat([df["home"], df["away"]]).unique()

	label_encoder = LabelEncoder()
	label_encoder.fit(all_teams)

	team_to_id = {team: int(label_encoder.transform([team])[0]) for team in all_teams}
	return team_to_id, label_encoder


def calculate_team_stats(game_result):
	"""
	Calculate passing and rushing yards for both teams from a simulated game.

	Args:
			game_result: Dictionary returned from sample_game()

	Returns:
			Dictionary with team statistics
	"""
	home_team = game_result["home_team"]
	away_team = game_result["away_team"]

	# Initialize stats
	stats = {
		home_team: {
			"passing_yards": 0,
			"rushing_yards": 0,
			"total_yards": 0,
			"touchdowns": 0,
			"turnovers": 0,
			"plays": 0,
		},
		away_team: {
			"passing_yards": 0,
			"rushing_yards": 0,
			"total_yards": 0,
			"touchdowns": 0,
			"turnovers": 0,
			"plays": 0,
		},
	}

	# Categorize plays
	passing_plays = [
		"Pass Reception",
		"Pass Incompletion",
		"Passing Touchdown",
		"Sack",
		"Two Point Pass",
		"Pass Interception Return",
	]
	rushing_plays = ["Rush", "Rushing Touchdown", "Two Point Rush"]
	turnover_plays = [
		"Interception",
		"Fumble Recovery (Opponent)",
		"Pass Interception Return",
	]

	for play in game_result["plays"]:
		offense_team = play["offense"]
		play_type = play["play_type"]
		yards = play["yards_gained"]

		# Count plays
		stats[offense_team]["plays"] += 1

		# Categorize yards
		if play_type in passing_plays:
			# For sacks, yards are negative passing yards
			stats[offense_team]["passing_yards"] += yards
		elif play_type in rushing_plays:
			stats[offense_team]["rushing_yards"] += yards
		# Note: Some plays like kickoffs, punts don't count toward offensive stats

		# Count touchdowns
		if play["scoring"] and "Touchdown" in play_type:
			stats[offense_team]["touchdowns"] += 1

		# Count turnovers (against the offense)
		if play_type in turnover_plays:
			stats[offense_team]["turnovers"] += 1

	# Calculate total yards
	for team in [home_team, away_team]:
		stats[team]["total_yards"] = (
			stats[team]["passing_yards"] + stats[team]["rushing_yards"]
		)

	return stats


def sample_game(
	model,
	home_team_name,
	away_team_name,
	team_to_id_mapping,
	max_plays=200,
	device="cpu",
	temperature=1.0,
):
	"""
	Sample a complete game between two teams using the trained model.

	Args:
	    model: Trained PlayByPlayModel
	    home_team_name: Name of the home team
	    away_team_name: Name of the away team
	    team_to_id_mapping: Dictionary mapping team names to IDs (from LabelEncoder)
	    max_plays: Maximum number of plays to simulate
	    device: Device to run inference on
	    temperature: Sampling temperature for play types (higher = more random)

	Returns:
	    Dictionary containing the sampled game data
	"""
	model.eval()
	model.to(device)

	# Get team IDs
	home_team_id = team_to_id_mapping.get(home_team_name)
	away_team_id = team_to_id_mapping.get(away_team_name)

	if home_team_id is None or away_team_id is None:
		available_teams = list(team_to_id_mapping.keys())[:10]  # Show first 10
		raise ValueError(
			f"Team names not found. Examples of available teams: {available_teams}"
		)

	# Initialize game state
	home_score = 0
	away_score = 0
	down = 1
	distance = 10
	yards_to_goal = 75  # Start at 25-yard line
	home_has_ball = 1  # Home team starts with ball
	quarter = 1
	play_count = 0
	drive_number = 1

	# Game history storage
	game_plays = []

	with torch.no_grad():
		while play_count < max_plays and quarter <= 4:
			# Prepare current game features (matching your model's expected input)
			current_features = (
				torch.tensor(
					[
						float(home_has_ball),  # home_has_ball
						float(home_score),  # home_score
						float(away_score),  # away_score
						float(down),  # down
						float(distance),  # distance
						float(yards_to_goal),  # yards_to_goal
					],
					dtype=torch.float32,
				)
				.unsqueeze(0)
				.unsqueeze(0)
				.to(device)
			)

			# Team IDs as tensors
			home_id = torch.tensor([home_team_id], dtype=torch.long).to(device)
			away_id = torch.tensor([away_team_id], dtype=torch.long).to(device)

			# Get model predictions
			play_logits, yards_pred, mean, logvar = model(
				home_id, away_id, current_features
			)

			# Sample play type with temperature
			play_probs = F.softmax(play_logits.squeeze() / temperature, dim=-1)
			play_type_id = torch.multinomial(play_probs, 1).item()
			play_type_name = (
				PLAY_TYPES[play_type_id]
				if play_type_id < len(PLAY_TYPES)
				else "Uncategorized"
			)

			# Sample yards gained with some realistic constraints
			predicted_yards = yards_pred.squeeze().item()

			# Add noise and apply realistic constraints based on play type
			if "Kickoff" in play_type_name:
				yards_gained = predicted_yards
			elif "Field Goal" in play_type_name:
				yards_gained = 0  # Field goals don't advance the ball
			elif "Punt" in play_type_name:
				yards_gained = predicted_yards
			elif "Sack" in play_type_name:
				yards_gained = predicted_yards
			elif "Touchdown" in play_type_name:
				yards_gained = max(
					yards_to_goal, predicted_yards
				)  # Ensure touchdown reaches end zone
			else:
				# Regular plays
				#yards_noise = np.random.normal(0, 2)
#				yards_gained = max(
#					-20, min(predicted_yards + yards_noise, yards_to_goal + 10)
#				)
				yards_gained = predicted_yards

			yards_gained = int(round(yards_gained))

			# Apply game logic
			scoring_play = False
			turnover = False
			new_drive = False

			if "Touchdown" in play_type_name or (
				yards_gained >= yards_to_goal and yards_to_goal > 0
			):
				# Touchdown scored
				scoring_play = True
				if home_has_ball:
					home_score += 7  # TD + XP assumed
				else:
					away_score += 7
				new_drive = True

			elif "Field Goal Good" in play_type_name:
				scoring_play = True
				if home_has_ball:
					home_score += 3
				else:
					away_score += 3
				new_drive = True

			elif "Safety" in play_type_name:
				scoring_play = True
				if home_has_ball:
					away_score += 2  # Defense gets points
				else:
					home_score += 2
				new_drive = True

			elif any(
				x in play_type_name
				for x in ["Interception", "Fumble Recovery (Opponent)"]
			):
				turnover = True
				new_drive = True

			elif "Punt" in play_type_name or (down == 4 and yards_gained < distance):
				# Punt or failed 4th down
				new_drive = True

			# Update field position and game state
			if new_drive:
				# Start new drive
				down = 1
				distance = 10
				if scoring_play or "Punt" in play_type_name:
					yards_to_goal = 75  # Reset to typical starting position
				elif turnover:
					yards_to_goal = 100 - max(
						0, yards_to_goal - yards_gained
					)  # Flip field
				home_has_ball = 1 - home_has_ball  # Switch possession
				drive_number += 1
			else:
				# Continue current drive
				new_yards_to_goal = max(0, yards_to_goal - yards_gained)
				yards_advanced = yards_to_goal - new_yards_to_goal

				if yards_advanced >= distance:
					# First down
					down = 1
					distance = 10
					yards_to_goal = new_yards_to_goal
				else:
					# Advance down
					down += 1
					distance = max(1, distance - yards_advanced)
					yards_to_goal = new_yards_to_goal

			# Store play data (matching your CSV structure)
			play_data = {
				"play_number": play_count + 1,
				"drive_number": drive_number,
				"offense": home_team_name if home_has_ball else away_team_name,
				"defense": away_team_name if home_has_ball else home_team_name,
				"home": home_team_name,
				"away": away_team_name,
				"offense_score": home_score if home_has_ball else away_score,
				"defense_score": away_score if home_has_ball else home_score,
				"period": quarter,
				"down": down,
				"distance": distance,
				"yards_to_goal": yards_to_goal,
				"yards_gained": yards_gained,
				"scoring": scoring_play,
				"play_type": play_type_name,
				"play_type_id": play_type_id,
				"home_score": home_score,
				"away_score": away_score,
			}

			game_plays.append(play_data)
			play_count += 1

			# End quarter after reasonable number of plays
			if play_count % 40 == 0:  # Rough approximation
				quarter += 1
				if quarter > 4:
					break

	return {
		"home_team": home_team_name,
		"away_team": away_team_name,
		"final_score": f"{home_team_name} {home_score}, {away_team_name} {away_score}",
		"total_plays": len(game_plays),
		"plays": game_plays,
		"home_final": home_score,
		"away_final": away_score,
	}

def print_pbp(game_result):
	for p in game_result['plays']:
		print(f"{p['down']}rd and {p['distance']}: {p['play_type']} for {p['yards_gained']}")


def print_game_summary(game_result):
	"""Print a detailed summary of the simulated game."""
	print(f"\n{'=' * 60}")
	print(f"FINAL SCORE: {game_result['final_score']}")
	print(f"{'=' * 60}")
	print(f"Total plays simulated: {game_result['total_plays']}")

	# Print key plays
	print(f"\nKey Plays:")
	touchdowns = []
	field_goals = []
	turnovers = []

	for play in game_result["plays"]:
		if play["scoring"] and "Touchdown" in play["play_type"]:
			touchdowns.append(
				f"Q{play['period']}: {play['offense']} - {play['play_type']} ({play['yards_gained']} yards)"
			)
		elif play["scoring"] and "Field Goal" in play["play_type"]:
			field_goals.append(
				f"Q{play['period']}: {play['offense']} - {play['play_type']}"
			)
		elif any(x in play["play_type"] for x in ["Interception", "Fumble Recovery"]):
			turnovers.append(
				f"Q{play['period']}: {play['play_type']} by {play['defense']}"
			)

	if touchdowns:
		print("  Touchdowns:")
		for td in touchdowns:
			print(f"    {td}")

	if field_goals:
		print("  Field Goals:")
		for fg in field_goals:
			print(f"    {fg}")

	if turnovers:
		print("  Turnovers:")
		for to in turnovers:
			print(f"    {to}")

	print(
		f"\nWinner: {game_result['home_team'] if game_result['home_final'] > game_result['away_final'] else game_result['away_team']}"
	)

	print_pbp(game_result)

# Example usage:
if __name__ == "__main__":
	# Load your trained model
	saved = torch.load("model.pt", weights_only=False)
	model = saved['model']

	# Create team mapping from your CSV data
	team_mapping, label_encoder = create_team_mapping_from_csv("pbp_data_2024.csv")

	# Sample a single game
	game = sample_game(model, "Purdue", "Alabama", team_mapping)
	print_game_summary(game)
	print_team_stats(game)

	# Sample multiple games for statistical analysis
	# games = sample_multiple_games(model, "Kansas City Chiefs", "Buffalo Bills",
	#                              team_mapping, num_games=20)
