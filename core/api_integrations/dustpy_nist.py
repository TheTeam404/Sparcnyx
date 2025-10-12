import functools
import json
import os
import time
import requests
from typing import Dict, Any, List, Optional, Tuple, Union
import sqlite3

from config import NIST_LIBS_API_BASE_URL, NIST_LIBS_CACHE_DB_PATH, UI_UPDATE_DELAY_MS
from core.errors import SparcnyxAPIError, SparcnyxDatabaseError
from core.logger import get_logger
from utils.file_utils import ensure_directory_exists

logger = get_logger(__name__)

class NISTLIBSClient:
    """
    Client for interacting with the NIST LIBS database API and managing a local cache.

    This class provides methods to query the NIST LIBS database for spectral lines
    based on elements and wavelength ranges, and caches results locally using SQLite
    to minimize API calls and improve performance. It also incorporates rate limiting
    to be a good API citizen.
    """

    _API_BASE_URL: str = NIST_LIBS_API_BASE_URL
    _CACHE_DB_PATH: str = NIST_LIBS_CACHE_DB_PATH
    _TABLE_NAME: str = 'nist_libs_lines'
    _API_RATE_LIMIT_DELAY: float = UI_UPDATE_DELAY_MS / 1000.0 # Convert ms to seconds

    def __init__(self):
        """
        Initializes the NISTLIBSClient, ensuring the cache database and table exist.
        """
        ensure_directory_exists(os.path.dirname(self._CACHE_DB_PATH))
        self._init_db()
        self._last_api_call_time = 0.0
        logger.info(f"NISTLIBSClient initialized. Cache DB: '{self._CACHE_DB_PATH}'.")

    def _init_db(self) -> None:
        """
        Initializes the SQLite database and creates the necessary table if it doesn't exist.
        The table stores NIST LIBS lines with key parameters for efficient lookup.
        """
        try:
            with sqlite3.connect(self._CACHE_DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self._TABLE_NAME} (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        element TEXT NOT NULL,
                        wavelength REAL NOT NULL,
                        ionization_state TEXT,
                        intensity_relative TEXT,
                        transition TEXT,
                        comments TEXT,
                        query_params TEXT NOT NULL, -- Store original query params as JSON
                        UNIQUE(element, wavelength, ionization_state) ON CONFLICT IGNORE
                    )
                """)
                conn.commit()
            logger.debug(f"NIST LIBS cache database table '{self._TABLE_NAME}' ensured to exist.")
        except sqlite3.Error as e:
            logger.critical(f"Failed to initialize NIST LIBS cache database at '{self._CACHE_DB_PATH}'. Details: {e}")
            raise SparcnyxDatabaseError(
                message="Failed to initialize NIST LIBS cache database.",
                details=str(e),
                db_name=self._CACHE_DB_PATH
            )

    def _insert_lines_into_cache(self, lines: List[Dict[str, Any]], query_params: Dict[str, Any]) -> None:
        """
        Inserts a list of NIST LIBS lines into the cache, including the original query parameters.

        Args:
            lines (List[Dict[str, Any]]): A list of dictionaries, each representing a spectral line.
            query_params (Dict[str, Any]): The parameters used to generate this API query, for cache invalidation/lookup.
        """
        if not lines:
            return

        try:
            with sqlite3.connect(self._CACHE_DB_PATH) as conn:
                cursor = conn.cursor()
                # Store query_params as a JSON string to uniquely identify cached results
                query_params_json = json.dumps(query_params, sort_keys=True)
                
                # Prepare a batch insert
                data_to_insert = []
                for line in lines:
                    # Ensure all expected keys are present, providing defaults for optional ones
                    element = line.get('element')
                    wavelength = line.get('wavelength')
                    ionization_state = line.get('ionization_state')
                    intensity = line.get('intensity_relative')
                    transition = line.get('transition')
                    comments = line.get('comments')

                    if element and wavelength: # Wavelength and element are critical
                        data_to_insert.append((
                            element, wavelength, ionization_state, intensity,
                            transition, comments, query_params_json
                        ))
                    else:
                        logger.warning(f"Skipping malformed NIST line during cache insert: {line}")
                
                if data_to_insert:
                    cursor.executemany(f"""
                        INSERT OR IGNORE INTO {self._TABLE_NAME} 
                        (element, wavelength, ionization_state, intensity_relative, transition, comments, query_params)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, data_to_insert)
                    conn.commit()
                    logger.debug(f"Inserted {len(data_to_insert)} NIST LIBS lines into cache.")
        except sqlite3.Error as e:
            logger.error(f"Failed to insert NIST LIBS lines into cache. Details: {e}")
            raise SparcnyxDatabaseError(
                message="Failed to write NIST LIBS data to local cache.",
                details=str(e),
                db_name=self._CACHE_DB_PATH
            )

    def _fetch_from_cache(self, query_params: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """
        Attempts to fetch spectral lines from the local SQLite cache based on query parameters.

        Args:
            query_params (Dict[str, Any]): The parameters of the API query.

        Returns:
            Optional[List[Dict[str, Any]]]: A list of matching spectral lines, or None if not found.
        """
        try:
            with sqlite3.connect(self._CACHE_DB_PATH) as conn:
                cursor = conn.cursor()
                query_params_json = json.dumps(query_params, sort_keys=True)

                # Query for lines that were fetched by exactly these query parameters
                cursor.execute(f"""
                    SELECT element, wavelength, ionization_state, intensity_relative, transition, comments
                    FROM {self._TABLE_NAME}
                    WHERE query_params = ?
                """, (query_params_json,))
                
                rows = cursor.fetchall()
                if rows:
                    lines = []
                    for row in rows:
                        lines.append({
                            'element': row[0],
                            'wavelength': row[1],
                            'ionization_state': row[2],
                            'intensity_relative': row[3],
                            'transition': row[4],
                            'comments': row[5],
                            'source': 'cache' # Indicate source for client
                        })
                    logger.info(f"Fetched {len(lines)} NIST LIBS lines from cache for query: {query_params}.")
                    return lines
                logger.debug(f"NIST LIBS cache miss for query: {query_params}.")
                return None
        except sqlite3.Error as e:
            logger.error(f"Failed to fetch NIST LIBS lines from cache. Details: {e}")
            return None # Treat as a cache miss if DB error occurs

    def _apply_rate_limit(self) -> None:
        """
        Ensures a minimum delay between API calls to respect rate limits.
        """
        elapsed = time.time() - self._last_api_call_time
        if elapsed < self._API_RATE_LIMIT_DELAY:
            sleep_time = self._API_RATE_LIMIT_DELAY - elapsed
            logger.debug(f"Applying API rate limit, sleeping for {sleep_time:.2f} seconds.")
            time.sleep(sleep_time)
        self._last_api_call_time = time.time()

    def query_nist_libs(self,
                        elements: Optional[Union[str, List[str]]] = None,
                        wavelength_min: Optional[float] = None,
                        wavelength_max: Optional[float] = None,
                        ionization_states: Optional[Union[str, List[str]]] = None,
                        include_cached: bool = True,
                        force_api_call: bool = False
                       ) -> List[Dict[str, Any]]:
        """
        Queries the NIST LIBS database for spectral lines.

        Args:
            elements (Optional[Union[str, List[str]]]): A single element symbol (e.g., 'Fe')
                                                        or a list of element symbols. Case-insensitive.
            wavelength_min (Optional[float]): Minimum wavelength in nm.
            wavelength_max (Optional[float]): Maximum wavelength in nm.
            ionization_states (Optional[Union[str, List[str]]]): A single ionization state
                                                                (e.g., 'I', 'II', 'III') or a list.
                                                                'I' for neutral, 'II' for singly ionized, etc.
            include_cached (bool): If True, attempts to fetch from local cache first. Defaults to True.
            force_api_call (bool): If True, bypasses the cache and directly calls the API. Defaults to False.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary represents a spectral line
                                  with keys like 'element', 'wavelength', 'ionization_state', 'intensity_relative',
                                  'transition', 'comments', and 'source' ('cache' or 'api').

        Raises:
            SparcnyxAPIError: If the API call fails or returns an unexpected response.
        """
        # Normalize inputs for consistent cache lookup and API request
        elements_list = [e.capitalize() for e in (elements if isinstance(elements, list) else [elements])] if elements else []
        ionization_list = [i.upper() for i in (ionization_states if isinstance(ionization_states, list) else [ionization_states])] if ionization_states else []

        query_params_for_cache = {
            "elements": sorted(elements_list),
            "wavelength_min": wavelength_min,
            "wavelength_max": wavelength_max,
            "ionization_states": sorted(ionization_list)
        }
        
        # 1. Try fetching from cache
        if include_cached and not force_api_call:
            cached_lines = self._fetch_from_cache(query_params_for_cache)
            if cached_lines is not None:
                return cached_lines
            
        # 2. If not in cache or force_api_call, hit the NIST API
        self._apply_rate_limit()

        params = {
            'units': 'nm', # Always request in nanometers
            'output': 'json', # Always request JSON output
            'order': 'Wavelength',
            'min_wavelength_nm': wavelength_min,
            'max_wavelength_nm': wavelength_max
        }
        if elements_list:
            params['elements'] = ','.join(elements_list)
        if ionization_list:
            params['ion_states'] = ','.join(ionization_list)

        # Remove None values from params
        params = {k: v for k, v in params.items() if v is not None}
        
        logger.info(f"Making API call to NIST LIBS with parameters: {params}")
        try:
            response = requests.get(self._API_BASE_URL, params=params, timeout=10)
            response.raise_for_status() # Raise an exception for HTTP errors (4xx or 5xx)
            
            data = response.json()
            
            if 'Error' in data:
                error_msg = data.get('Error', 'Unknown API error')
                logger.error(f"NIST LIBS API returned an error: {error_msg}. Query params: {params}")
                raise SparcnyxAPIError(
                    message=f"NIST LIBS API error: {error_msg}.",
                    api_endpoint=self._API_BASE_URL,
                    http_status=response.status_code,
                    details=f"Query parameters: {params}"
                )

            lines_raw = data.get('lines', [])
            
            # Process raw lines into a consistent format
            processed_lines: List[Dict[str, Any]] = []
            for line_data in lines_raw:
                wavelength_str = line_data.get('wavelength')
                try:
                    # NIST API often returns wavelength as a string with potential errors, or complex structure
                    if isinstance(wavelength_str, list) and wavelength_str:
                        wavelength = float(wavelength_str[0]) # Take the first if multiple are given
                    else:
                        wavelength = float(wavelength_str)
                except (ValueError, TypeError):
                    logger.warning(f"Skipping line due to invalid wavelength format: {wavelength_str}")
                    continue

                processed_lines.append({
                    'element': line_data.get('element'),
                    'wavelength': wavelength,
                    'ionization_state': line_data.get('ion_state'),
                    'intensity_relative': line_data.get('intensity_relative'),
                    'transition': line_data.get('transition'),
                    'comments': line_data.get('comments'),
                    'source': 'api' # Indicate source for client
                })
            
            # Cache the newly fetched data
            self._insert_lines_into_cache(processed_lines, query_params_for_cache)
            
            logger.info(f"Successfully fetched {len(processed_lines)} NIST LIBS lines from API.")
            return processed_lines

        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error during NIST LIBS API call: {e}. Response: {e.response.text}")
            raise SparcnyxAPIError(
                message=f"HTTP error connecting to NIST LIBS API: {e.response.status_code}",
                api_endpoint=self._API_BASE_URL,
                http_status=e.response.status_code,
                details=e.response.text
            )
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error during NIST LIBS API call: {e}")
            raise SparcnyxAPIError(
                message="Could not connect to NIST LIBS API. Check internet connection.",
                api_endpoint=self._API_BASE_URL,
                details=str(e)
            )
        except requests.exceptions.Timeout as e:
            logger.error(f"Timeout during NIST LIBS API call: {e}")
            raise SparcnyxAPIError(
                message="NIST LIBS API request timed out.",
                api_endpoint=self._API_BASE_URL,
                details=str(e)
            )
        except requests.exceptions.RequestException as e:
            logger.error(f"An unexpected request error occurred during NIST LIBS API call: {e}")
            raise SparcnyxAPIError(
                message="An unexpected error occurred during NIST LIBS API request.",
                api_endpoint=self._API_BASE_URL,
                details=str(e)
            )
        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON response from NIST LIBS API: {e}. Response: {response.text[:500]}...")
            raise SparcnyxAPIError(
                message="Invalid JSON response from NIST LIBS API.",
                api_endpoint=self._API_BASE_URL,
                http_status=response.status_code if 'response' in locals() else None,
                details=str(e)
            )
        except SparcnyxDatabaseError: # Re-raise database errors from cache insertion
            raise
        except Exception as e:
            logger.critical(f"An unhandled error occurred in query_nist_libs: {e}", exc_info=True)
            raise SparcnyxAPIError(
                message="An unexpected internal error occurred while querying NIST LIBS.",
                details=str(e)
            )

# Example Usage (for testing/demonstration, will be integrated into elemental_id.py)
if __name__ == '__main__':
    # Configure logging for standalone test
    from sparcnyx.core.logger import configure_logging
    configure_logging(log_level=10) # Set to DEBUG for verbose output

    client = NISTLIBSClient()

    print("\n--- Querying Iron (Fe) lines between 300-400 nm ---")
    try:
        fe_lines = client.query_nist_libs(elements='Fe', wavelength_min=300, wavelength_max=400)
        for i, line in enumerate(fe_lines[:5]): # Print first 5
            print(f"  {i+1}. {line.get('element')} {line.get('ionization_state')}: {line.get('wavelength'):.3f} nm (Intensity: {line.get('intensity_relative', 'N/A')}, Source: {line.get('source')})")
        print(f"Total Fe lines found: {len(fe_lines)}")
    except SparcnyxAPIError as e:
        print(f"Error querying NIST LIBS: {e.message} - {e.details}")
    except SparcnyxDatabaseError as e:
        print(f"Database error: {e.message} - {e.details}")

    print("\n--- Querying multiple elements (Al, Cu) lines around 500-600 nm, bypassing cache ---")
    try:
        al_cu_lines = client.query_nist_libs(elements=['Al', 'Cu'], wavelength_min=500, wavelength_max=600, force_api_call=True)
        for i, line in enumerate(al_cu_lines[:5]): # Print first 5
            print(f"  {i+1}. {line.get('element')} {line.get('ionization_state')}: {line.get('wavelength'):.3f} nm (Intensity: {line.get('intensity_relative', 'N/A')}, Source: {line.get('source')})")
        print(f"Total Al, Cu lines found: {len(al_cu_lines)}")
    except SparcnyxAPIError as e:
        print(f"Error querying NIST LIBS: {e.message} - {e.details}")
    except SparcnyxDatabaseError as e:
        print(f"Database error: {e.message} - {e.details}")

    print("\n--- Querying Carbon (C) lines, specifying ionization state ---")
    try:
        c_ii_lines = client.query_nist_libs(elements='C', ionization_states='II', wavelength_min=100, wavelength_max=300)
        for i, line in enumerate(c_ii_lines[:5]): # Print first 5
            print(f"  {i+1}. {line.get('element')} {line.get('ionization_state')}: {line.get('wavelength'):.3f} nm (Intensity: {line.get('intensity_relative', 'N/A')}, Source: {line.get('source')})")
        print(f"Total C II lines found: {len(c_ii_lines)}")
    except SparcnyxAPIError as e:
        print(f"Error querying NIST LIBS: {e.message} - {e.details}")
    except SparcnyxDatabaseError as e:
        print(f"Database error: {e.message} - {e.details}")

    print("\n--- Querying a very narrow range (should be fast, likely cached) ---")
    try:
        narrow_range_lines = client.query_nist_libs(elements='Fe', wavelength_min=370.0, wavelength_max=370.1)
        for i, line in enumerate(narrow_range_lines):
            print(f"  {i+1}. {line.get('element')} {line.get('ionization_state')}: {line.get('wavelength'):.3f} nm (Source: {line.get('source')})")
        print(f"Total narrow range lines found: {len(narrow_range_lines)}")
    except SparcnyxAPIError as e:
        print(f"Error querying NIST LIBS: {e.message} - {e.details}")
    except SparcnyxDatabaseError as e:
        print(f"Database error: {e.message} - {e.details}")

    print("\n--- Querying for an element that might not exist or a range with no lines ---")
    try:
        no_lines = client.query_nist_libs(elements='Xy', wavelength_min=100, wavelength_max=200)
        print(f"Found {len(no_lines)} lines for Xy. (Expected 0)")
    except SparcnyxAPIError as e:
        print(f"Error querying NIST LIBS: {e.message} - {e.details}")
    except SparcnyxDatabaseError as e:
        print(f"Database error: {e.message} - {e.details}")
    
    # Clean up the test database for subsequent runs
    try:
        if os.path.exists(NIST_LIBS_CACHE_DB_PATH):
            os.remove(NIST_LIBS_CACHE_DB_PATH)
            print(f"\nCleaned up test database: {NIST_LIBS_CACHE_DB_PATH}")
    except Exception as e:
        print(f"Error during database cleanup: {e}")