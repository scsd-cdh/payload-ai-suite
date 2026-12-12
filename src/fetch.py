"""Utilities for fetching data for the model
"""

from pathlib import Path
import requests
import csv
import json
import time
import os
from mlops import GCSHandler
from datetime import datetime, timezone
import dataset_spec
import preprocess
from paths import resolve_path, get_eonet_dir, get_data_dir, get_firms_dir
from enum import Enum


from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session
import numpy as np
import pandas as pd
import pygeohash as pgh
from selenium import webdriver
from selenium.webdriver.common.by import By
from pyproj import Proj, Transformer

from PIL import Image

import logging
logger = logging.getLogger(__name__)

class Source(Enum):
    EONET = "eonet"
    FIRMS = "firms"

    def __str__(self):
        return self.value

    @classmethod
    def from_string(cls, source_str):
        try:
            return cls[source_str.upper()]
        except KeyError:
            raise ValueError(f"Invalid source: {source_str}. Must be one of {list(cls)}.")


class ProgressTracker:
    """Tracks progress of location processing across different data sources (EONET, FIRMS, etc)."""

    # Legacy workflow starts at event 125
    LEGACY_START_INDEX = 125

    def __init__(self, filepath=None):
        if filepath is None:
            filepath = resolve_path('progress_counter/locations_ledger.json')
        self.filepath = filepath
        self.progress = self._load_progress()

    def _load_progress(self):
        """Load existing progress from file or create new."""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load progress file: {e}. Starting fresh.")

        # Default structure - start at legacy index
        return {
            "current_event_index": self.LEGACY_START_INDEX,
            "events": {}
        }

    def save_progress(self):
        """Save current progress to file."""
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        with open(self.filepath, 'w') as f:
            json.dump(self.progress, f, indent=2)

    def get_event_progress(self, event_id):
        """Get progress for a specific event."""
        return self.progress["events"].get(event_id, {
            "locations_generated": 0,
            "locations_processed": 0,
            "location_status": {}
        })

    def update_event_progress(self, event_id, locations_generated=None, location_index=None, status=None):
        """Update progress for an event and/or specific location."""
        if event_id not in self.progress["events"]:
            self.progress["events"][event_id] = {
                "locations_generated": 0,
                "locations_processed": 0,
                "location_status": {}
            }

        event = self.progress["events"][event_id]

        if locations_generated is not None:
            event["locations_generated"] = locations_generated

        if location_index is not None and status is not None:
            event["location_status"][str(location_index)] = status
            # Update processed count
            event["locations_processed"] = sum(
                1 for s in event["location_status"].values()
                if s == "completed"
            )

        self.save_progress()

    def should_skip_location(self, event_id, location_index):
        """Check if a location has already been processed."""
        event = self.get_event_progress(event_id)
        return event["location_status"].get(str(location_index)) == "completed"

    def get_resume_point(self):
        """Get the event index to resume from."""
        return self.progress.get("current_event_index", 0)

    def update_current_event_index(self, index):
        """Update the current event index being processed."""
        self.progress["current_event_index"] = index
        self.save_progress()


def nasa_firms_api():
    """
    Fetches data availability from NASA FIRMS API.

    This function uses the NASA FIRMS API to retrieve data availability in CSV format.
    The API key is retrieved from the environment variable `NASA_KEY`.

    https://firms.modaps.eosdis.nasa.gov/api/ Fire Information for Resource Management System
    /api/area/csv/[NASA_KEY]/[SOURCE]/[AREA_COORDINATES]/[DAY_RANGE]/[DATE]

    Returns:
        pd.DataFrame: A DataFrame containing the data availability information for NASA FIRMS.
    """
    # List of Sensors to Query
    SENSORS = [
    "MODIS_NRT",        # corresponds to MCD14DL.NRT.0061
    "VIIRS_NOAA20_NRT", # corresponds to VJ114IMGT_NRT.002
    ]

    data_frames = []

    for sensor in SENSORS:
        try:
            # Fetch data for each sensor with a time range of 1 day
            # This will fetch data for the last 24 hours
            # You can adjust the time range as needed

            df = fetch_sensor_data(sensor, time_range=1)
            if df is not None:
                data_frames.append(df)
        except Exception as e:
            logger.error(f"Error fetching data for {sensor}: {e}")

    all_filtered_fires = pd.concat(data_frames, ignore_index=True)

    json_file_name = "./events/firms/events_{}.json".format(datetime.now().strftime("%Y%m%d"))

    # Ensure the directory exists
    firms_dir = resolve_path("events/firms")
    os.makedirs(firms_dir, exist_ok=True)

    json_file_name = os.path.join(firms_dir, "events_{}.json".format(datetime.now().strftime("%Y%m%d")))
    all_filtered_fires.to_json(json_file_name, orient="records")

    return all_filtered_fires


def fetch_sensor_data(sensor, time_range) -> pd.DataFrame:
    """
    Fetches sensor data for a given sensor and time range.

    Args:
        sensor (str): The sensor to query (e.g., 'MODIS_NRT', 'VIIRS_NOAA20_NRT').
        time_range (str): The time range for the query in number of days preceding the current day.

    Returns:
        pd.DataFrame: A DataFrame containing the sensor data.
    """

    NASA_KEY = os.getenv("NASA_KEY")

    if not NASA_KEY:
        raise RuntimeError("Please set NASA_KEY in your environment variables.")

    url = (
        f"https://firms.modaps.eosdis.nasa.gov/"
        f"api/area/csv/{NASA_KEY}/{sensor}/world/{time_range}"
    )

    logger.info(f"Fetching data for sensor: {sensor}")


    fires_df = pd.read_csv(url)

    # Check if the DataFrame is empty
    if fires_df.empty:
        logger.warning(f"No data found for sensor: {sensor} with time range: {time_range}")
        raise ValueError(f"No data found for sensor: {sensor} with time range: {time_range}")

    # inject SOURCE and DAY_RANGE
    fires_df["SOURCE"]  = sensor
    fires_df["DAY_RANGE"] = time_range

    fires_filtered_df = fires_df[["SOURCE", "DAY_RANGE", "latitude", "longitude", "acq_date", "acq_time", "confidence", "instrument"]].copy()

    return fires_filtered_df



def setup_auth():
    """
    Sets up OAuth2 authentication for Copernicus Data Space Ecosystem.

    Retrieves an access token using client credentials and returns it for use in API requests.

    Returns:
        dict: A dictionary containing the access token and related information.
    """
    # Your client credentials
    # If not set, please check README for further information.
    client_id = os.getenv("CLIENT_ID")
    client_secret = os.getenv("CLIENT_SECRET")


    # Create a session
    client = BackendApplicationClient(client_id=client_id)
    oauth = OAuth2Session(client=client)

    # Get token for the session
    token = oauth.fetch_token(token_url='https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token',
                            client_secret=client_secret, include_client_id=True)

    # All requests using this session will have an access token automatically added
    return token['access_token']

def retrieve_eonet_cross_reference():
    """Fetches wildfire data from the EONET API and saves it to a JSON file.

    The data is retrieved from the EONET API's wildfire category and saved to
    `events/categories.json`.

    Returns:
        None
    """
    # Code used to gather cross referencing data
    wildfire_url = "https://eonet.gsfc.nasa.gov/api/v3/categories/wildfires"
    response = requests.get(url=wildfire_url)
    data = response.json()

    # Ensure events directory exists
    events_dir = resolve_path("events")
    os.makedirs(events_dir, exist_ok=True)

    categories_path = os.path.join(events_dir, "categories.json")
    with open(categories_path, 'w', encoding='utf-8') as f:
         json.dump(data, f, ensure_ascii=False, indent=4)


def extract_eonet_coordinates(file_path=None):
    if file_path is None:
        file_path = resolve_path('events/categories.json')
    """Extracts coordinates from the EONET categories JSON file.

    Args:
        file_path (str): Path to the JSON file containing EONET wildfire events. Defaults to './events/categories.json'.

    Returns:
        list: A list of coordinates in the format [[lon, lat], [lon, lat], ...].
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Extract coordinates from the events
        coordinates = []
        for event in data.get('events', []):
            if 'geometry' in event:
                for geo in event['geometry']:
                    if geo.get('type') == 'Point':
                        coordinates.append(geo.get('coordinates'))

        if not coordinates:
            raise ValueError("No valid coordinates found in the JSON file.")

        return [coordinates]

    except Exception as e:
        logger.error(f"Error extracting coordinates: {e}")
        return None

def extract_time_ranges_from_eonet(file_path=None):
    if file_path is None:
        file_path = resolve_path('events/categories.json')
    """Extracts time ranges from the EONET categories JSON file and converts them to the required format.

    Args:
        file_path (str): Path to the JSON file containing EONET wildfire events. Defaults to '../events/categories.json'.

    Returns:
        list of dict: A list of time ranges in the format [{"from": "YYYY-MM-DDTHH:MM:SSZ", "to": "YYYY-MM-DDTHH:MM:SSZ"}].
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Extract time ranges from the events
        time_ranges = []
        for event in data.get('events', []):
            if 'geometry' in event:
                for geo in event['geometry']:
                    if 'date' in geo:
                        start_time = geo['date']
                        # Assuming a default duration of 2 days for the time range
                        end_time = (pd.to_datetime(start_time) + pd.Timedelta(days=2)).strftime('%Y-%m-%dT%H:%M:%SZ')
                        time_ranges.append({"from": start_time, "to": end_time})

        if not time_ranges:
            raise ValueError("No valid time ranges found in the JSON file.")

        return time_ranges

    except Exception as e:
        logger.error(f"Error extracting time ranges: {e}")
        return []

MANIFEST_PATH = "manifests/downloads.csv"
MANIFEST_FIELDS = [
    "file", "geohash", "lon", "lat", "event_source", "event_from", "capture_from",
    "capture_to", "time_offset_days", "role", "sensor", "bands", "sample_type",
    "width", "height", "format", "downloaded_at",
]
_EXTENSIONS = {"image/png": "png", "image/tiff": "tiff", "image/jpeg": "jpg"}


def _output_extension(response, request):
    """File extension from the response's real content type, else from the request."""
    content_type = (getattr(response, "headers", {}) or {}).get("Content-Type", "")
    content_type = content_type.split(";")[0].strip().lower()
    if content_type not in _EXTENSIONS:
        responses = request.get("output", {}).get("responses", [{}])
        content_type = responses[0].get("format", {}).get("type", dataset_spec.MIME_TYPE)
    return _EXTENSIONS.get(content_type, dataset_spec.FILE_FORMAT)


def append_manifest(row, manifest_path=None):
    """Add one downloaded tile to the manifest CSV (created with a header if missing)."""
    path = manifest_path or resolve_path(MANIFEST_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in MANIFEST_FIELDS})


def write_image(response, metadata, source: Source, location=None, use_gcs=False,
                time_offset_days=0, manifest_path=None):
    """Save a downloaded tile (locally or to GCS) and record it in the manifest.

    The file is named '<geohash>_<YYYYMMDD>.<ext>' (dataset_spec.tile_name), with
    the extension taken from the response's real content type, so captures of the
    same place on different dates never overwrite each other.

    Args:
        response (requests.Response): The response holding the image bytes.
        metadata (dict): The request that produced it (build_process_request).
        source (Source): Event source (FIRMS or EONET).
        location (Location): Where and when the event happened.
        use_gcs (bool): Upload to GCS instead of saving locally.
        time_offset_days (int): How far the capture window was moved from the event.
        manifest_path (str): Manifest CSV; defaults to MANIFEST_PATH in the project.

    Returns:
        str: Where the image was written, or None if writing failed.
    """
    try:
        capture = metadata["input"]["data"][0]["dataFilter"]["timeRange"]
        extension = _output_extension(response, metadata)
        filename = f"{dataset_spec.tile_name(location.geohash, capture['from'])}.{extension}"
        content_type = next((t for t, e in _EXTENSIONS.items() if e == extension), dataset_spec.MIME_TYPE)

        if use_gcs:
            gcs = GCSHandler()
            date_str = datetime.now().strftime('%Y%m%d')
            destination = f"raw_data/{source}/to_process/{date_str}/{filename}"
            if not gcs.upload_bytes(response.content, destination, content_type=content_type):
                raise IOError(f"GCS upload failed for {destination}")
            logger.info(f"Image successfully uploaded to gs://{gcs.bucket_name}/{destination}")
        else:
            directory = get_firms_dir() if source == Source.FIRMS else get_eonet_dir()
            os.makedirs(directory, exist_ok=True)
            destination = os.path.join(directory, filename)
            with open(destination, 'wb') as f:
                f.write(response.content)
            logger.info(f"Image successfully saved to {destination}")

        lon, lat = location.coordinates[0], location.coordinates[1]
        append_manifest({
            "file": filename,
            "geohash": location.geohash,
            "lon": lon,
            "lat": lat,
            "event_source": str(source),
            "event_from": location.time["from"],
            "capture_from": capture["from"],
            "capture_to": capture["to"],
            "time_offset_days": time_offset_days,
            # 'event' tiles are fire/smoke candidates, 'before_event' tiles 'neither'
            # candidates; the real label comes from labelling, not from this column.
            "role": "event" if time_offset_days == 0 else
                    ("before_event" if time_offset_days < 0 else "after_event"),
            "sensor": dataset_spec.SENSOR,
            "bands": "|".join(dataset_spec.STORED_BANDS),
            "sample_type": dataset_spec.SAMPLE_TYPE,
            "width": metadata["output"]["width"],
            "height": metadata["output"]["height"],
            "format": extension,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, manifest_path)
        return destination
    except Exception as e:
        logger.error(f"Error writing image: {e}")
        return None

def convert_coords_to_bbox(longitude, latitude, buffer_distance=5000):
    wgs84 = Proj(proj="latlong", datum="WGS84")
    utm_zone = int((longitude + 180) / 6) + 1
    utm = Proj(proj="utm", zone=utm_zone, datum="WGS84")

    transformer_to_utm = Transformer.from_proj(wgs84, utm, always_xy=True)
    transformer_to_wgs84 = Transformer.from_proj(utm, wgs84, always_xy=True)

    x_center, y_center = transformer_to_utm.transform(longitude, latitude)

    if not all(map(lambda x: abs(x) < 1e8, [x_center, y_center])):
        raise ValueError("UTM transform failed. Check input coordinates.")

    x_min = x_center - buffer_distance
    x_max = x_center + buffer_distance
    y_min = y_center - buffer_distance
    y_max = y_center + buffer_distance

    sw_lon, sw_lat = transformer_to_wgs84.transform(x_min, y_min)
    ne_lon, ne_lat = transformer_to_wgs84.transform(x_max, y_max)

    return {
        "bbox": [sw_lon, sw_lat, ne_lon, ne_lat]
    }

class Location:
    def __init__(self, coordinates, time, geohash=None, bbox=None):
        # coordinates are [lon, lat], as in GeoJSON (EONET) and extract_firms_data
        self.coordinates = coordinates
        self.time = time
        logger.debug(f"Location time: {self.time}")
        self.geohash = self.create_geohash(coordinates)
        self.bbox = convert_coords_to_bbox(coordinates[0], coordinates[1],
                                           buffer_distance=dataset_spec.TILE_HALF_WIDTH_M)
        logger.debug(f"Location bbox: {self.bbox}")
    def create_geohash(self, coordinates):
        # Latitude is coordinates[1]. Passing the longitude as latitude clamped every
        # place beyond +/-90 degrees longitude, so different fires could share a name.
        lon, lat = coordinates[0], coordinates[1]
        return pgh.encode(latitude=lat, longitude=lon,
                          precision=dataset_spec.GEOHASH_LENGTH)


def shift_time_range(time_range, days):
    """Move a {"from", "to"} capture window by a number of days (negative = earlier)."""
    if not days:
        return dict(time_range)
    shift = pd.Timedelta(days=days)
    fmt = '%Y-%m-%dT%H:%M:%SZ'
    return {key: (pd.to_datetime(time_range[key]) + shift).strftime(fmt) for key in ("from", "to")}


def build_process_request(location, time_offset_days=0):
    """Sentinel Hub Process API request for one tile in the reference format (dataset_spec).

    Args:
        location (Location): Where and when the event happened.
        time_offset_days (int): Move the capture window, e.g. -60 for the same
            place two months before the event (candidate 'neither' images).

    Returns:
        dict: The request body.
    """
    bands = list(dataset_spec.STORED_BANDS)
    evalscript = f"""
//VERSION=3
function setup() {{
  return {{
    input: [{{bands: {json.dumps(bands)}, units: "DN"}}],
    output: {{bands: {len(bands)}, sampleType: "{dataset_spec.SAMPLE_TYPE}"}}
  }};
}}

function evaluatePixel(sample) {{
  return [{", ".join(f"sample.{band}" for band in bands)}];
}}
"""
    time_range = shift_time_range(location.time, time_offset_days)
    return {
        "input": {
            "bounds": {"bbox": location.bbox['bbox']},
            "data": [{
                "type": dataset_spec.SENSOR,
                "dataFilter": {"timeRange": {"from": time_range["from"], "to": time_range["to"]}},
            }],
        },
        "output": {
            "width": dataset_spec.TILE_PIXELS,
            "height": dataset_spec.TILE_PIXELS,
            "responses": [{"identifier": "default", "format": {"type": dataset_spec.MIME_TYPE}}],
        },
        "evalscript": evalscript,
    }

def extract_firms_data(file_path=None):
    """Extracts both time ranges and coordinates from the FIRMS data.

    This function processes the FIRMS database and extracts time ranges and coordinates
    from the same rows.

    Returns:
        tuple: A tuple containing:
            - time_ranges (list): [{"from": "YYYY-MM-DDTHH:MM:SSZ", "to": "YYYY-MM-DDTHH:MM:SSZ"}]
            - coordinates (list): [[lon, lat], [lon, lat], ...]
    """
    try:
        if file_path is None:
            file_path = resolve_path("events/firms")
        folder = Path(file_path).resolve()

        # Concatenate all JSON files in the folder
        if not folder.exists():
            raise FileNotFoundError(f"Folder {file_path} does not exist.")

        dfs = [pd.read_json(file) for file in folder.glob("*.json")]
        df = pd.concat(dfs, ignore_index=True)

        # Extract time ranges and coordinates from the DataFrame
        time_ranges = []
        coordinates = []

        print(f"Extracting FIRMS data from {len(df)} rows...")
        for row in df.itertuples():
            # Extract time range
            start_time = pd.to_datetime(str(row.acq_date) + str(row.acq_time).zfill(4), format='%Y-%m-%d%H%M').strftime('%Y-%m-%dT%H:%M:%SZ')
            end_time = (pd.to_datetime(start_time) + pd.Timedelta(days=2)).strftime('%Y-%m-%dT%H:%M:%SZ')
            time_ranges.append({"from": start_time, "to": end_time})

            # Extract coordinates
            lon = row.longitude
            lat = row.latitude
            coordinates.append([lon, lat])
        print(f"Extracted {len(time_ranges)} time ranges and {len(coordinates)} coordinates from FIRMS data.")


        return time_ranges, [coordinates]

    except Exception as e:
        logger.error(f"Error extracting FIRMS data: {e}")
        return [], []


def create_locations( source:Source, amount=135, progress_tracker=None,):
    """Creates a list of Location objects based on data in event directory.

    This function extracts time ranges and coordinates from the EONET wildfire data and future FIRMS database
    and uses them to create Location objects, starting from the last processed entry
    if a progress tracker is provided.

    Args:
        amount (int): The number of Location objects to process from the starting point. Defaults to 135.
        progress_tracker (ProgressTracker): Optional progress tracker instance.

    Returns:
        list: A list of Location objects.
    """
    # list of dict entries in the form {'from': '2023-08-05T17:59:00Z', 'to': '2023-08-07T17:59:00Z'}
    locations = []
    coordinates = []
    time_ranges = []

    if source == Source.EONET:
        time_ranges = extract_time_ranges_from_eonet()
        coordinates = extract_eonet_coordinates()
    elif source == Source.FIRMS:
        time_ranges, coordinates = extract_firms_data()


    print(f"Extracted {len(time_ranges)} {source} time ranges and {len(coordinates[0])} coordinates.")


    # Get resume point if using progress tracker
    start_entry = 0
    if progress_tracker:
        start_entry = progress_tracker.get_resume_point()
        logger.info(f"Resuming from entry {start_entry}")

    logger.info(f"Creating locations from {start_entry} to {start_entry + amount}")

    # Process 'amount' number of locations starting from start_entry
    for entry in range(start_entry, start_entry + amount):
        location = Location(coordinates[0][entry], time=time_ranges[entry])
        location.entry_index = entry

        # Skip if already processed (using geohash as unique ID)
        if progress_tracker and progress_tracker.should_skip_location(location.geohash, 0):
            logger.info(f"Skipping already processed location: {location.geohash}")
            # Still update the current index even when skipping
            if progress_tracker:
                progress_tracker.update_current_event_index(entry + 1)
            continue

        locations.append(location)

        # Update progress tracker - set to next entry to process
        if progress_tracker:
            progress_tracker.update_current_event_index(entry + 1)

    return locations

def validate_query(target, auth):
    """Vaildiate data availibitly for the given location parameters.
    Args:
        target (Location): Location object to check database for (specifically time range and bbox)
        auth (dict): Dict of oauth HTTP header request info.
    """
    date = f"{target.time['from']}/.."
    data = {
        "bbox": target.bbox['bbox'],
        "datetime": date,
        "collections": ["sentinel-2-l2a"],
        "limit": 10,
        "fields": {"include": ["properties.gsd"]},
    }
    url = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
    response = requests.post(url, json=data, headers=auth)
    logger.debug(f"Response content: {response.content}")

def copernicus_query(use_gcs=False, amount=135, time_offset_days=0):
    """Download Sentinel-2 tiles at FIRMS and EONET fire events, in the reference format.

    Every tile is built by build_process_request (bands, size and bit depth from
    dataset_spec), saved as '<geohash>_<YYYYMMDD>.png' and recorded in the
    manifest (manifests/downloads.csv). Labels are not set here: tiles go to
    the events folders (or GCS raw_data/) to be labelled.

    Args:
        use_gcs (bool): Whether to upload images to GCS instead of saving locally
        amount (int): Total number of locations to process (default 135)
        time_offset_days (int): Move each capture window, e.g. -60 to get the same
            places two months before the fire as candidate 'neither' images. Each
            offset keeps its own progress ledger, so it visits the same locations
            as the offset-0 run.

    Returns:
        None
    """
    ACCESS_TOKEN = setup_auth()
    headers={f"Authorization" : f"Bearer {ACCESS_TOKEN}"}
    locations = {}

    # One ledger per offset: an offset run starts from the same first location
    ledger = None
    if time_offset_days:
        ledger = resolve_path(f"progress_counter/locations_ledger_offset{time_offset_days:+d}d.json")
    progress_tracker = ProgressTracker(ledger)

    # Create locations from FIRMS data
    try:
        firms_locations = create_locations(source=Source.FIRMS, amount=amount, progress_tracker=progress_tracker)
        locations[Source.FIRMS]= firms_locations
    except Exception as e:
        logger.warning(f"{e}: FIRMS location creation failed. Have you run --nasa-firms yet?")

    # Create locations from EONET data
    try:
        eonet_locations = create_locations(source=Source.EONET, amount=amount, progress_tracker=progress_tracker)
        locations[Source.EONET] = eonet_locations
    except Exception as e:
        logger.warning(f"{e}: EONET location creation failed. Have you run --eonet-crossref yet?")

    logger.info(f"Will process {len(locations)} unprocessed locations")

    if not locations:
        logger.warning(f"No locations were created. Something went terribly wrong.")
        return

    url = "https://sh.dataspace.copernicus.eu/api/v1/process"
    for source, locations in locations.items():
        for location in locations:
            try:
                request = build_process_request(location, time_offset_days)
                response = requests.post(url, json=request, headers=headers)

                if response.status_code == 200 and write_image(
                        response, metadata=request, location=location, use_gcs=use_gcs,
                        source=source, time_offset_days=time_offset_days):
                    progress_tracker.update_event_progress(location.geohash, location_index=0, status="completed")
                    logger.info(f"Completed location {location.geohash}")
                else:
                    progress_tracker.update_event_progress(location.geohash, location_index=0, status="failed")
                    logger.error(f"{response.status_code}: error in request for {location.geohash}, outputting content for debugging {response.content[:500]}")
            except Exception as e:
                # Mark location as failed on any exception
                progress_tracker.update_event_progress(location.geohash, location_index=0, status="failed")
                logger.error(f"Exception processing location {location.geohash}: {e}")

def batch_data_downloader_selenium(url=None, max_pages=9):
    """Downloads images from a Flickr album using Selenium.

    Args:
        url (str, optional): URL of the Flickr album. Defaults to a hardcoded URL.
        max_pages (int, optional): Maximum number of pages to scrape. Defaults to 9.

    Returns:
        int: The number of images downloaded.
    """
    # TODO: Hardcoded url for now, if needed expose this for customization
    url = "https://www.flickr.com/photos/esa_events/albums/72157716491073681/"
    destination = resolve_path("data/labeled/no")
    driver = webdriver.Chrome()  # Make sure you have chromedriver installed
    driver.get(url)
    downloaded = 0
    last_height = driver.execute_script("return document.body.scrollHeight")

    # TODO: figure out how to go past 100
    # either pagination or rate limit
    # might need to retrieve next page element.
    while True:
        # Scroll down
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)  # Wait for images to load
        # Get all image elements
        images = driver.find_elements(By.TAG_NAME, 'img')
        # Download new images
        for img in images[downloaded:]:
            src = img.get_attribute('src')
            if src and src.startswith('http'):
                try:
                    response = requests.get(src)
                    filepath = os.path.join(destination, f'image_{downloaded}.jpg')
                    with open(filepath, 'wb') as f:
                        f.write(response.content)
                    logger.info(f"Downloaded: {filepath}")
                    downloaded += 1
                except Exception as e:
                    logger.error(f"Error downloading image: {e}")
        # Check if we've reached the bottom
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height
    driver.quit()
    return downloaded


def convert_sen2fire_labeled(root_dir=None, output_dir=None, use_nir=False):
    """
    Based on:
    Xu, Y., Berg, A., & Haglund, L. (2024).
    Sen2Fire: A Challenging Benchmark Dataset for Wildfire Detection using Sentinel Data.
    arXiv preprint arXiv:2403.17884

    Converts Sen2Fire .npz files into RGB or RGB+NIR PNG images stored in labeled yes/no folders

    Args:
        root_dir (str): Path to Sen2Fire dataset
        output_dir (str): Path to labeled data folder
    """
    if root_dir is None:
        root_dir = resolve_path("data/sen2fire")
    if output_dir is None:
        output_dir = resolve_path("data/labeled")
    #TODO: to access the npz files -> url:https://zenodo.org/records/10881058
    scenes = {
        # for training
        "scene1": "yes",
        "scene2": "yes",
        # for validation
        "scene3": "no",
        "scene4": "no"
    }
    # dataset folders
    os.makedirs(os.path.join(output_dir, "yes"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "no"), exist_ok=True)

    for scene, label in scenes.items():
        scene_path = os.path.join(root_dir, scene)

        # Check if scene directory exists
        if not os.path.exists(scene_path):
            logger.warning(f"Scene directory not found: {scene_path}")
            continue

        try:
            npz_files = [f for f in os.listdir(scene_path) if f.endswith(".npz")] # collect all the .npz files in the folder
        except Exception as e:
            logger.error(f"Error listing files in {scene_path}: {e}")
            continue

        for fname in npz_files:
            fpath = os.path.join(scene_path, fname)
            try:
                data = np.load(fpath) # loading the data
                img = data["image"]  # shape: (12, H, W) -- 13 bands with 512 x 512 patches
                mask = data["label"]  # shape: (H, W)

                logger.debug(f"Processing {fname}: image shape {img.shape}, mask shape {mask.shape}")

                # if fire is present if the pixel is 1
                fire_present = int(np.any(mask)) # collection of fire data
                # override if fire is actually present
                final_label = "yes" if fire_present else "no"
                logger.debug(f"Fire present in {fname}: {fire_present} -> label: {final_label}")

                # Extract RGB
                channels = [3, 2, 1]
                # B2 - Blue (1) python index
                # B3 - Green (2)
                # B4 - Red (3)

                if use_nir: # NIR Band
                    # Store NIR first (NIR, Red, Green, Blue), the same layout as the
                    # Sentinel-2 download; preprocess.read_image() expects it
                    channels.insert(0, 7) # B8 - NIR (7)
                    logger.debug(f"Using NIR - channels: {channels}")

                img_crop = img[channels, :, :]  # shape: (3 or 4, 512, 512)
                logger.debug(f"After channel extraction: shape {img_crop.shape}")

                #shapes of the images should be formatted with 512 x 512 height
                img_crop = np.transpose(img_crop, (1, 2, 0))  # shape: (512, 512, 3 or 4)
                logger.debug(f"After transpose: shape {img_crop.shape}")

                #checking for correct height and width
                assert img_crop.shape[0] == 512 and img_crop.shape[1] == 512, \
                    f"Unexpected image shape: {img_crop.shape}"# error

                out_file = os.path.join(output_dir, final_label, f"{scene}_{fname.replace('.npz', '.png')}") # goes into the dataset based on yes or no

                if use_nir:
                    # Reference format (dataset_spec): raw values in 16 bits, no
                    # per-tile stretching, so tiles stay comparable with the
                    # Sentinel-2 download. Reflectance stored as 0-1 floats is
                    # scaled to the 0-10000 digital numbers the download uses.
                    raw = img_crop.astype(np.float64)
                    if raw.max() <= 1.5:
                        raw = raw * 10000
                    stored = np.clip(np.rint(raw), 0, 65535).astype(np.uint16)
                    preprocess.write_stored_bands(out_file, stored)
                else:
                    # RGB only (not the reference format): 8-bit, stretched per tile
                    img_norm = (img_crop / img_crop.max()) * 255
                    Image.fromarray(img_norm.astype(np.uint8)).save(out_file)
                logger.info(f"Saved: {out_file}")

            except Exception as e: # logging errors
                logger.warning(f"Failed to process {fpath}: {e}")
