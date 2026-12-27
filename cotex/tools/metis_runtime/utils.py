# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted the Metis tool runtime for local training.
# See LICENSE in the repository root for upstream terms.

import hashlib


def hash_requests(data):
    """
    Hash the input data to create a unique identifier.

    Args:
        data: Input data to hash

    Returns:
        str: Hexadecimal hash string
    """
    # Convert the data to a string and encode it
    data_str = str(data).encode("utf-8")
    hash_object = hashlib.sha256()
    hash_object.update(data_str)
    return hash_object.hexdigest()
