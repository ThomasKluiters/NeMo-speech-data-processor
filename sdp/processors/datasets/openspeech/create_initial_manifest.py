# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import dataclasses
import os.path
import xml.etree.ElementTree as ET
from typing import Dict, Optional, List, Tuple

import requests
from tqdm import tqdm

from sdp.processors.base_processor import DataEntry, BaseParallelProcessor
from sdp.utils.common import load_manifest


@dataclasses.dataclass
class Record:
    """A dataclass to hold information about a media record."""
    id: str
    license: str
    description: str
    video_filepath: str


def _parse_record(record_element: ET.Element, namespaces: dict) -> Optional[Record]:
    """Parses a single <record> XML element into a Record object."""
    license_url = record_element.find('.//oi:license', namespaces)
    identifier = record_element.find('.//oi:identifier', namespaces)
    description = record_element.find('.//oi:description', namespaces)

    if description is not None:
        description = description.text

    if license_url is not None:
        license_url = license_url.text

    if identifier is not None:
        identifier = identifier.text
    else:
        return None

    quality_preference = ['sd', 'intermediate', 'hd', 'source']

    media_elements = record_element.findall('.//oi:medium[@format]', namespaces)
    available_videos = {
        medium.get('format'): medium.text
        for medium in media_elements if medium.text
    }

    selected_video_url = None
    for quality in quality_preference:
        if quality in available_videos:
            selected_video_url = available_videos[quality]
            break
    if selected_video_url is None:
        for medium in media_elements:
            for media_format in ["mp4", "webm", "ogv"]:
                if media_format in medium.text:
                    selected_video_url = medium.text

    if selected_video_url is not None:
        return Record(
            id=identifier,
            license=license_url,
            description=description,
            video_filepath=selected_video_url
        )
    return None


def query_records(resumption_token: Optional[str] = None) -> Tuple[
    Optional[str], List[Record], Optional[int]]:
    """
    Queries the Open Beelden OAI-PMH feed for a batch of records.

    Args:
        resumption_token: An optional token to retrieve the next batch of records.

    Returns:
        A tuple containing:
        - The next resumption token (or None if it's the last page).
        - A list of Record objects for the current batch.
        - The total number of records in the entire list.
    """
    if resumption_token:
        query_url = f"https://www.openbeelden.nl/feeds/oai/?verb=ListRecords&resumptionToken={resumption_token}"
    else:
        query_url = "https://www.openbeelden.nl/feeds/oai/?verb=ListRecords&metadataPrefix=oai_oi"

    try:
        response = requests.get(query_url)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"An error occurred during the request: {e}")
        return None, [], None,

    namespaces = {
        'oai': 'http://www.openarchives.org/OAI/2.0/',
        'oi': 'http://www.openbeelden.nl/oai/'
    }

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as e:
        print(f"Error parsing XML: {e}")
        return None, [], None

    record_elements = root.findall('.//oai:record', namespaces)
    records = [_parse_record(el, namespaces) for el in record_elements]
    valid_records = [rec for rec in records if rec is not None]

    resumption_token_element = root.find('.//oai:resumptionToken', namespaces)

    if resumption_token_element is not None:
        next_token = resumption_token_element.text
        total_size_str = resumption_token_element.get('completeListSize')

        total_size = int(total_size_str) if total_size_str and total_size_str.isdigit() else None
    else:
        next_token, total_size = None, None

    return next_token, valid_records, total_size


def query_all_records():
    """
    Queries and retrieves all records.
    It uses the 'completeListSize' and 'cursor' from the API response to track progress.

    Returns:
        A list of all Record objects from the feed.
    """
    resumption_token, all_records, total_size = query_records()

    with tqdm(total=total_size, desc="Querying all records") as pbar:
        pbar.update(len(all_records))

        while resumption_token:
            resumption_token, records, _ = query_records(resumption_token)
            all_records.extend(records)
            pbar.update(len(records))

    return all_records


class CreateInitialManifestOpenSpeech(BaseParallelProcessor):
    """
    Processor for creating initial manifest for the OpenSpeech multilingual dataset.
    Dataset link: https://openimages.eu/.

    Args:
        **kwargs: Additional keyword arguments to be passed to the base class `BaseParallelProcessor`.

    Returns:
        This processor generates an initial manifest file with the following fields::
        
            {
                "video_filepath": <path to the audio file>,
                "license": <license>,
                "description": <description>
            }
    """

    def read_manifest(self):
        if os.path.exists(self.output_manifest_file):
            return load_manifest(self.output_manifest_file)
        return [
            {
                "video_filepath": record.video_filepath,
                "license": record.license,
                "id": record.id,
                "description": record.description
            } for record in query_all_records()
        ]

    def process_dataset_entry(self, data_entry: Dict[str, object]):
        return [DataEntry(data=data_entry)]

if __name__ == '__main__':
    query_all_records()