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
    header_identifier_el = record_element.find('./oai:header/oai:identifier', namespaces)
    if header_identifier_el is None or header_identifier_el.text is None:
        return None
    identifier = header_identifier_el.text.strip()

    license_el = record_element.find('.//oi:license', namespaces)
    description_el = record_element.find('.//oi:description', namespaces)

    license_url = license_el.text.strip() if (license_el is not None and license_el.text) else None
    description = description_el.text.strip() if (description_el is not None and description_el.text) else None

    quality_preference = ['sd', 'intermediate', 'hd', 'source']

    media_elements = record_element.findall('.//oi:medium[@format]', namespaces)
    available_videos = {
        m.get('format'): m.text.strip()
        for m in media_elements if m.text
    }

    selected_video_url = None
    for quality in quality_preference:
        if quality in available_videos:
            selected_video_url = available_videos[quality]
            break

    if selected_video_url is None:
        for m in media_elements:
            if not m.text:
                continue
            for media_format in ("mp4", "webm", "ogv"):
                if media_format in m.text:
                    selected_video_url = m.text.strip()
                    break
            if selected_video_url:
                break

    if selected_video_url is not None:
        return Record(
            id=identifier,
            license=license_url,
            description=description,
            video_filepath=selected_video_url
        )
    return None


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
