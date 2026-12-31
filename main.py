#!/usr/bin/env python3

import common  # noqa: F401, I001
import gzip

import argparse 
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

from qwen3_asr_support.pipeline import AlignedASR

def run_asr_aligned(args):
    pipeline = AlignedASR(asr_model_id=args.asr_model, aligner_model_id=args.aligner_model, local_files_only=args.local_files_only, offload_immediately=args.reduce_memory)
    for f in args.files:
        output_dir : Path = args.output_dir if args.output_dir else f.parent
        output_filename = f.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = ""
        if args.gzip:
            suffix += ".gz"
        output_dest = output_dir / f"{output_filename}.json{suffix}"
        if not args.overwrite and output_dest.exists():
            logger.info(f"skipping {output_dest}, file already exists and not overwriting.")
            continue
        logger.info(f"Processing {f}, writing to {output_dest}")
        r =  pipeline.process(f, language=args.language, force_vad=args.force_vad, checkpoint_dir=args.checkpoint_dir)

        
        
        open_func = gzip.open if args.gzip else open
        with open_func(output_dest, "wt") as f:
            as_json = r.model_dump_json(indent=2)
            f.write(as_json)

def run_asr_scores(args):
    pipeline = AlignedASR(asr_model_id=args.asr_model, aligner_model_id=args.aligner_model, local_files_only=args.local_files_only, offload_immediately=args.reduce_memory)

    requested_tokens = None
    if args.requested_tokens is not None:
        requested_tokens = [int(a.strip()) for a in args.requested_tokens.split(",") if a.strip()]
    
    for f in args.files:
        output_dir = args.output_dir if args.output_dir else f.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        output_filename = f.stem
        output_dest = output_dir / f"{output_filename}.json"
        if not args.overwrite and output_dest.exists():
            print(f"skipping {output_dest}, file exists")
            continue
        r =  pipeline.asr_chunk_scores( f, requested_tokens=requested_tokens, language=args.language)
        print(r)
        with open(output_dest, "w") as f:
            as_json = r.model_dump_json(indent=2)
            f.write(as_json)
        

def run_dump_tokenizer_dict(args):
    pipeline = AlignedASR(asr_model_id=args.asr_model, aligner_model_id=args.aligner_model, local_files_only=args.local_files_only, offload_immediately=args.reduce_memory)

    dictionary = pipeline.tokenizer_dictionary()

    output_dir = args.output_dir
    output_dest = output_dir / "tokenizer_dict.json"
    with open(output_dest, "w") as f:
        json.dump(dictionary, f, ensure_ascii=False, indent=1)


    if args.text:
        exp = pipeline.expected_tokens(text=args.text, language=args.text_language)
        for ind in exp:
            print(f"{ind}: {dictionary[ind]}")
            
        

if __name__ == "__main__":
    # Create a parser with some subcommands
    parser = argparse.ArgumentParser(description="asr thingy")
    _ = parser.add_argument(
        "-v",
        "--verbose",
        help="Enable verbose output",
        action="store_true",
        default=False,
    ) 
    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="sub-command help")
    
    asr_model_id = "Qwen/Qwen3-ASR-0.6B-hf"
    aligner_model_id = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    parser_run_asr_aligned = subparsers.add_parser("asr_aligned", help="run asr with alignment")
    parser_run_asr_aligned.add_argument("--allow-download", dest="local_files_only", default=True, action="store_false")
    parser_run_asr_aligned.add_argument("--reduce-memory", default=False, action="store_true")
    parser_run_asr_aligned.add_argument("--asr-model", type=str, help="The asr model to use %(default)s", default=asr_model_id)
    parser_run_asr_aligned.add_argument("--aligner-model", type=str, help="The aligner model to use %(default)s", default=aligner_model_id)
    parser_run_asr_aligned.add_argument("--force-vad", default=False, help="Force VAD to always run. %(default)s", action="store_true")
    parser_run_asr_aligned.add_argument("--overwrite", default=False, help="Overwrite existing files instead of skipping them. %(default)s", action="store_true")
    parser_run_asr_aligned.add_argument("-z", "--gzip", default=False, help="Write gzipped files %(default)s", action="store_true")
    parser_run_asr_aligned.add_argument("--checkpoint-dir", default=None, help="If set, use this directory to write checkpoints that can be resumed from. %(default)s", type=Path)
    parser_run_asr_aligned.add_argument("files",
        nargs='+',
         type=Path,
         help="Paths to operate on, retrieve https://huggingface.co/datasets/bezzam/audio_samples/resolve/main/librispeech_mr_quilter.wav as an example",
    )
    
    parser_run_asr_aligned.add_argument("--language", type=str, default=None, help="Language to use for asr %(default)s")
    parser_run_asr_aligned.add_argument("--output-dir",  type=Path,  default=None, help="Output dir to write json files to, defaults to directory of input file." )
    
    parser_run_asr_aligned.set_defaults(func=run_asr_aligned)
    
    
    parser_run_asr_scores = subparsers.add_parser("asr_scored", help="run asr with scores")
    parser_run_asr_scores.add_argument("--allow-download", dest="local_files_only", default=True, action="store_false")
    parser_run_asr_scores.add_argument("--reduce-memory", default=False, action="store_true")
    parser_run_asr_scores.add_argument("--asr-model", type=str, help="The asr model to use %(default)s", default=asr_model_id)
    parser_run_asr_scores.add_argument("--aligner-model", type=str, help="The aligner model to use %(default)s", default=aligner_model_id)
    parser_run_asr_scores.add_argument("--overwrite", default=False, help="Overwrite existing files instead of skipping them. %(default)s", action="store_true")
    parser_run_asr_scores.add_argument("--language", type=str, default=None, help="Language to use for asr %(default)s")
    parser_run_asr_scores.add_argument("files",
        nargs='+',
         type=Path,
         help="Paths to operate on, retrieve https://huggingface.co/datasets/bezzam/audio_samples/resolve/main/librispeech_mr_quilter.wav as an example",
    )
    parser_run_asr_scores.add_argument("--requested-tokens", type=str, help="score against these tokens, comma separated integers", default=None);
    
    parser_run_asr_scores.add_argument("--output-dir",  type=Path,  default=None, help="Output dir to write json files to, defaults to directory of input file." )
    
    parser_run_asr_scores.set_defaults(func=run_asr_scores)


    parser_run_dump_tokenizer_dict = subparsers.add_parser("dump_tokenizer", help="Dump tokenizer dictionary")
    parser_run_dump_tokenizer_dict.add_argument("--allow-download", dest="local_files_only", default=True, action="store_false")
    parser_run_dump_tokenizer_dict.add_argument("--reduce-memory", default=False, action="store_true")
    parser_run_dump_tokenizer_dict.add_argument("--asr-model", type=str, help="The asr model to use %(default)s", default=asr_model_id)
    parser_run_dump_tokenizer_dict.add_argument("--aligner-model", type=str, help="The aligner model to use %(default)s", default=aligner_model_id)
    parser_run_dump_tokenizer_dict.add_argument("--output-dir",  type=Path,  default=Path("/tmp/"), help="Output dir to write json files to, defaults to directory of input file." )
    parser_run_dump_tokenizer_dict.add_argument("--text-language",  type=str,  default=None, help="Create tokens for this text." )
    parser_run_dump_tokenizer_dict.add_argument("--text",  type=str,  default=None, help="Create tokens for this text." )
    parser_run_dump_tokenizer_dict.set_defaults(func=run_dump_tokenizer_dict)
    
 
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    numba_logger = logging.getLogger("numba")
    numba_logger.setLevel(logging.WARNING)
    # Execute the selected command's function
    if args.command:
        args.func(args)
    else:
        parser.print_help()
