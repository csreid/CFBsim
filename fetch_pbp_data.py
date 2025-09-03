from dotenv import load_dotenv

load_dotenv()

import os
import requests
import pandas as pd


def main():
	headers = {"Authorization": f"Bearer {os.environ['CFB_API_TOKEN']}"}

	data = []

	for week in range(20):
		response = requests.get(
			f"https://api.collegefootballdata.com/plays?year=2024&week={week}",
			headers=headers,
		)
		response_json = response.json()
		print(f"Fetched {len(response_json)} rows for week {week}...")

		newdata = [
			{
				"game_id": row["gameId"],
				"drive_number": row["driveNumber"],
				"play_number": row["playNumber"],
				"offense": row["offense"],
				"defense": row["defense"],
				"home": row["home"],
				"away": row["away"],
				"offense_score": row["offenseScore"],
				"defense_score": row["defenseScore"],
				"period": row["period"],
				"clock_minutes": row["clock"]["minutes"],
				"clock_seconds": row["clock"]["seconds"],
				"offense_timeouts": row["offenseTimeouts"],
				"defense_timeouts": row["defenseTimeouts"],
				"yardline": row["yardline"],
				"yards_to_goal": row["yardsToGoal"],
				"down": row["down"],
				"distance": row["distance"],
				"yards_gained": row["yardsGained"],
				"scoring": row["scoring"],
				"play_type": row["playType"],
				"play_text": row["playText"],
				"wallclock": row["wallclock"],
			}
			for row in response_json
		]

		data = data + newdata

		print(f"\t after append, data is now {len(data)} long")

	df = pd.DataFrame(data)

	df.to_csv("pbp_data_2024.csv", index=False)


if __name__ == "__main__":
	main()
