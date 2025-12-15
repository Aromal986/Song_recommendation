from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
import difflib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load data
song_data = pd.read_csv('Popular_Spotify_Songs.csv', encoding='latin1')

selected_features = ['track_name', 'artist(s)_name', 'released_year']

for feature in selected_features:
    song_data[feature] = song_data[feature].fillna("")

combined_features = (
    song_data['track_name'] + " " +
    song_data['artist(s)_name'] + " " +
    song_data['released_year'].astype(str)
)

vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)
similarity = cosine_similarity(feature_vectors)

list_of_all_tracks = song_data['track_name'].to_list()

class SongRequest(BaseModel):
    song: str

@app.get("/")
def root():
    return {"message": "Song Recommendation API"}

@app.post("/recommendation")
def recommend(request: SongRequest):
    track_name = request.song

    find_close_match = difflib.get_close_matches(
        track_name,
        list_of_all_tracks
    )

    if not find_close_match:
        return {"error": "Song not found"}

    close_match = find_close_match[0]

    song_index = song_data[song_data.track_name == close_match].index[0]

    similarity_score = list(enumerate(similarity[song_index]))

    sorted_similar_songs = sorted(
        similarity_score,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for index, score in sorted_similar_songs[1:30]:
        recommendations.append({
            "track": song_data.iloc[index]['track_name'],
            "artist": song_data.iloc[index]['artist(s)_name']
        })

    return {
        "searched_song": close_match,
        "recommendations": recommendations
    }

