import logging
import os
import subprocess

import numpy as np

#: Largest SLURM array index on the GeoOcean cluster (MaxArraySize = 10000).
MAX_ARRAY_INDEX = 9999


def write_array_in_file(array: np.ndarray, filename: str) -> None:
    """
    Write an array in a file.

    Parameters
    ----------
    array : np.ndarray
        The array to be written. Can be 1D or 2D.
    filename : str
        The name of the file.
    """

    with open(filename, "w") as f:
        if array.ndim == 1:
            for item in array:
                f.write(f"{item}\n")
        elif array.ndim == 2:
            for row in array:
                f.write(" ".join(map(str, row)) + "\n")
        else:
            raise ValueError("Only 1D and 2D arrays are supported")


def copy_files(src: str, dst: str) -> None:
    """
    Copy binary file(s) from source to destination.
    For non-binary files, use the file as a jinja template.

    Parameters
    ----------
    src : str
        The source file.
    dst : str
        The destination file.
    """

    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        for file in os.listdir(src):
            with open(file, "rb") as f:
                content = f.read()
            with open(os.path.join(dst, file), "wb") as f:
                f.write(content)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, "rb") as f:
            content = f.read()
        with open(dst, "wb") as f:
            f.write(content)


def slurm_array_blocks(lines: np.ndarray, max_index: int = MAX_ARRAY_INDEX) -> list[tuple[int, np.ndarray]]:
    """
    Split 1-based case lines into SLURM array blocks below the array-size limit.

    Parameters
    ----------
    lines : np.ndarray
        1-based lines of ``case_dirs.txt`` to run, increasing.
    max_index : int, optional
        Largest array index allowed. Default :data:`MAX_ARRAY_INDEX`.

    Returns
    -------
    list of (int, np.ndarray)
        ``(offset, lines)`` per block; the task ids are ``lines - offset``
        (1..max_index) and the array script adds ``OFFSET`` back.
    """

    lines = np.sort(np.asarray(lines, dtype=int))
    blocks = []
    for b in np.unique((lines - 1) // max_index):
        block = lines[(lines - 1) // max_index == b]
        blocks.append((int(b * max_index), block))
    return blocks


def slurm_array_spec(ids: np.ndarray) -> str:
    """SLURM ``--array`` ranges (``1-5,8,10-12``) of increasing task ids."""

    ids = np.asarray(ids, dtype=int)
    breaks = np.flatnonzero(np.diff(ids) != 1) + 1
    parts = []
    for run in np.split(ids, breaks):
        parts.append(f"{run[0]}" if run.size == 1 else f"{run[0]}-{run[-1]}")
    return ",".join(parts)


def submit_slurm_array_blocks(
    script: str,
    lines: np.ndarray,
    cwd: str,
    max_parallel: int | None = None,
    logger: logging.Logger | None = None,
) -> list[str]:
    """
    Submit an array script over *lines* in blocks, each after the previous one.

    The script must read its ``case_dirs.txt`` line as
    ``SLURM_ARRAY_TASK_ID + OFFSET``.

    Parameters
    ----------
    script : str
        Path of the array script.
    lines : np.ndarray
        1-based lines of ``case_dirs.txt`` to run.
    cwd : str
        Folder ``sbatch`` runs in.
    max_parallel : int, optional
        Maximum simultaneously running tasks per block (``%`` throttle).
    logger : logging.Logger, optional
        Logs one line per submitted block.

    Returns
    -------
    list of str
        SLURM job ids, one per block.
    """

    jobs: list[str] = []
    for offset, block in slurm_array_blocks(lines):
        array = slurm_array_spec(block - offset)
        if max_parallel is not None:
            array += f"%{int(max_parallel)}"
        command = ["sbatch", "--parsable", f"--array={array}", f"--export=ALL,OFFSET={offset}"]
        if jobs:
            command.append(f"--dependency=afterany:{jobs[-1]}")
        result = subprocess.run(command + [script], cwd=cwd, capture_output=True, text=True, check=True)
        jobs.append(result.stdout.strip().split(";")[0])
        if logger is not None:
            logger.info(f"Submitted job {jobs[-1]}: lines {block[0]}-{block[-1]} (OFFSET {offset})")
    return jobs
