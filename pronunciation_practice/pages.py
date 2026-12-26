
from aiohttp import web
from jinja2 import Environment, PackageLoader, select_autoescape, FileSystemLoader
from pathlib import Path
from .data_filetree import FileDataTree, determine_tree_position, TreePosition
from .model import DataEntry, DataTree


THIS_PATH = Path(__file__).parent.absolute()

# 1. Configure the template directory
env = Environment(loader=FileSystemLoader(THIS_PATH/"templates"))


def render_page(request, path):
    if path.startswith("/entry/"):
        path = path[len("/entry/"):]
    # Perform the lookup.
    content : TreePosition | None = determine_tree_position(request.app["content"], path)
    if content is None:
        raise web.HTTPNotFound(text=f"Item {path} not found")


    expected_tokens = None
    if isinstance(content.item, DataTree):
        template = env.get_template("landing.html")

    elif isinstance(content.item, DataEntry):
        template = env.get_template("entry.html")
        
        # this is an entry... which means that we should have tokens on hand that we don't have yet.
        config = request.app["config"]
        expected_tokens = request.app["pipeline"]._worker._pipeline.expected_tokens(text=content.item.token_text(), language=config.language)
    else:
        raise NotImplementedError("dont have page template, item was incorrect type?")

    data = {
            "item": content.item,
            "next_item": content.next_item,
            "previous_item": content.previous_item,
            "parent_item": content.parent_item,
            "path_here": "/entry" + ("/" if path else "") + path,
            "path_here_split" : path.split("/"),
            "path_without_entry": path,
            "expected_tokens": expected_tokens,
            "str": str,
        }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
 

def landing(request) -> web.Response:
    return render_page(request, "")

def page_entry(request) -> web.Response:
    return render_page(request, path = request.path)

def page_download(request) -> web.Response:
    path = request.path.removeprefix("/download/")
    
    # Perform the lookup.
    content : TreePosition | None = determine_tree_position(request.app["content"], path)
    if content is None:
        raise web.HTTPNotFound(text=f"Item {path} not found")
    if isinstance(content.item, DataTree):
        raise web.HTTPNotFound(text=f"{path} is not downloadable, it is a directory.")
    return web.FileResponse(content.item.audio_path())
