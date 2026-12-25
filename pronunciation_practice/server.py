#!/usr/bin/env python3

# Keep at top, it loads the .env file
import sys
from pathlib import Path
THIS_PATH = Path(__file__).parent.absolute()
print(THIS_PATH)
sys.path.insert(0, str(THIS_PATH.parent))
import common

# Rest of includes here.

import numpy as np 
from aiohttp import web
import aiohttp
import argparse
from qwen3_asr_support.pipeline import AlignedASR

from torchcodec.decoders import AudioDecoder
import asyncio
import yaml
import json

from .model import DataEntry, DataTree, PracticeConfig
from .data_filetree import FileDataTree

from .pages import landing,  page_entry, page_download

import io
from qwen3_asr_support.pipeline_worker import TestAbstraction, PipelineWorker, PipelineAbstraction, AsyncTask, TaskType


async def handle(request):
    if request.path == "/main.js":
        with open(THIS_PATH/'main.js', "r") as f:
            z = f.read()
            z = z.replace("/*INSERT_SKIP_TOKENS*/", ",".join(str(a) for a in request.app["config"].skip_tokens))
        return web.Response(text=z, content_type = "text/javascript")
    # elif request.path.startswith("/tree"):
    #     return page_tree(request)
    elif request.path.startswith("/entry"):
        return page_entry(request)
    elif request.path.startswith("/download"):
        return page_download(request)
    elif request.path == "/":
        print("landing")
        return landing(request)
        return web.FileResponse(THIS_PATH/'index.html')
    


    
async def websocket_handler(request):
    pipeline_worker = request.app['pipeline']

    ws = web.WebSocketResponse()
    await ws.prepare(request)
    loop = asyncio.get_running_loop()


    async for msg in ws: 
        if msg.type == aiohttp.WSMsgType.TEXT:
            if msg.data == 'close':
                await ws.close()
            else:
                await ws.send_str(msg.data + '/answer')
        elif msg.type == aiohttp.WSMsgType.ERROR:
            print(f'ws connection closed with exception {ws.exception()}')
        elif msg.type == aiohttp.WSMsgType.BINARY:
            #waveform, sample_rate = torchaudio.load(msg.data)
            #audio_handler.write(msg.data) 
            #for waveform in decoder: 
            #    print(f"Got waveform that was {len(waveform)} long at  Hz.")
            #print(f"Got packed of {len(msg.data)} long")
            task_type = TaskType.ASR_CHUNK_SCORES
            # task_type = TaskType.ASR_CHUNK
            # asr_chunk(self, audio_fragment, time_shift: float = 0.0)
             
          
            audio_waveform = np.frombuffer(msg.data, dtype=np.float32) 
            payload = {
                "audio_fragment": [audio_waveform],
                "topk": 20,
            }
            if request.app["config"].language_asr:
                payload["language"] = request.app["config"].language_asr
            #print(payload)
            task = AsyncTask(type=task_type, payload=payload)
            def pipeline_entry(data):
                f = pipeline_worker.enqueue(data)
                try: 
                    r = f.result().model_dump_json()
                except Exception as e:
                    r = str(e)
                return r
            result = await loop.run_in_executor(None, pipeline_entry, task)
            #print(f"  result was: {result}")
            await ws.send_str(result)
            # This is a float32 array.
            # Cool, convert this into ehm, the actual samples, and dispatch to the pipeline?
             
    print('websocket connection closed')

    return ws


app = web.Application()
app.add_routes([
                web.get('/', handle),
                web.get('/main.js', handle),
                web.get('/entry/{path:.+}', handle),
                #web.get('/entry/{path:.+}', handle),
                web.get('/download/{path:.+}', handle),
                web.get('/ws', websocket_handler)])
app.router.add_static('/assets', path=THIS_PATH / "assets", show_index=True)

def run_server(args):

    with args.config.open() as f:
        d = yaml.safe_load(f.read())
        config = PracticeConfig.model_validate(d["pronunciation_practice"])

    app["config"] = config
    
    
    if not args.skip_pipeline:
        align = args.align
        pipeline = AlignedASR(asr_model_id=args.asr_model, aligner_model_id=args.aligner_model, local_files_only=args.local_files_only, offload_immediately=args.reduce_memory, align=align)
        tokenizer_dictionary = pipeline.tokenizer_dictionary()
        work_abstraction = PipelineAbstraction(pipeline)
        pipeline_worker = PipelineWorker(work_abstraction, idle_period_s=args.idle_duration)
        app["pipeline"] = pipeline_worker
        if args.dump_tokenizer:
            with open("/tmp/qwen3_tokenizer.json", "w") as f:
                json.dump({k: v for k,v in enumerate(tokenizer_dictionary)}, f, indent=2, ensure_ascii=False)
        app["tokenizer_dictionary"] = tokenizer_dictionary
        print("Skipping tokens: ")
        for k in config.skip_tokens:
            print(f" {k}: {tokenizer_dictionary[k]}")

    ssl_context = None
    if args.ssl:
        import ssl
        ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        
        # Load your certificate and private key files
        ssl_context.load_cert_chain(certfile=THIS_PATH/"certs"/'cert.pem', keyfile=THIS_PATH/"certs"/'key.pem')

    port = args.port
    if ssl_context is not None:
        port = args.ssl_port

    web.run_app(app, port=port, ssl_context=ssl_context)


if __name__ == '__main__':
    # Create a parser with some subcommands
    parser = argparse.ArgumentParser(description="asr server")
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
    parser_run_asr_aligned = subparsers.add_parser("server", help="run asr with alignment")
    parser_run_asr_aligned.add_argument("--allow-download", dest="local_files_only", default=True, action="store_false")
    parser_run_asr_aligned.add_argument("--reduce-memory", default=False, action="store_true")
    parser_run_asr_aligned.add_argument("--asr-model", type=str, help="The asr model to use %(default)s", default=asr_model_id)
    parser_run_asr_aligned.add_argument("--aligner-model", type=str, help="The aligner model to use %(default)s", default=aligner_model_id)
    parser_run_asr_aligned.add_argument("--ssl",  default=False, action="store_true", help="use ssl, for ios to use mic")
    parser_run_asr_aligned.add_argument("--ssl-port",  type=int,  default=8001, help="Port to bind to when using ssl" )
    parser_run_asr_aligned.add_argument("--align", dest="align", default=False, action="store_true", help="Enable alignment")
    parser_run_asr_aligned.add_argument("--idle-duration",  type=float,  default=30, help="The idle duration after which the model is moved to cpu." )
    parser_run_asr_aligned.add_argument("--config",  type=Path,  default=Path(THIS_PATH / "config.yaml"), help="The configuration file to load." )
    parser_run_asr_aligned.add_argument("--dump-tokenizer",   default=False, action="store_true", help="dump tokenizer to /tmp/" )
    parser_run_asr_aligned.add_argument("data_dir",   nargs="?", default=Path(".."), help="Directory in which to find the data." )
    
    
    parser_run_asr_aligned.add_argument("--port",  type=int,  default=8000, help="Port to bind to." )
    parser_run_asr_aligned.add_argument("--skip-pipeline",  default=False,  action="store_true", help="Do not register pipeline in app, no asr." )
    
    parser_run_asr_aligned.set_defaults(func=run_server)



    args = parser.parse_args()

    # Parse the data tree and mount it into the application.
    content = FileDataTree(args.data_dir)
    app["content"] = content

    # Execute the selected command's function
    if args.command:
        args.func(args)
    else:
        parser.print_help()
