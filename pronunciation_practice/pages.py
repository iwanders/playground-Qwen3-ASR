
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


    if isinstance(content.item, DataTree):
        template = env.get_template("landing.html")

    elif isinstance(content.item, DataEntry):
        template = env.get_template("entry.html")
    else:
        raise NotImplementedError("dont have page template, item was incorrect type?")

    print(content)
    data = {
            "item": content.item,
            "next_item": content.next_item,
            "previous_item": content.previous_item,
            "parent_item": content.parent_item,
            "path_here": "/entry" + ("/" if path else "") + path,
            "path_without_entry": path,
            "str": str,
        }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
 

def landing(request) -> web.Response:
    return render_page(request, "")

def page_entry(request) -> web.Response:
    return render_page(request, path = request.path)

def page_download(request) -> web.Response:
    path = request.path
    if path.startswith("/download/"):
        path = path[len("/download/"):]
    # Perform the lookup.
    content : TreePosition | None = determine_tree_position(request.app["content"], path)
    if content is None:
        raise web.HTTPNotFound(text=f"Item {path} not found")
    if isinstance(content.item, DataTree):
        raise web.HTTPNotFound(text=f"{path} is not downloadable, it is a directory.")
    return web.FileResponse(content.item.audio_path())
