
from aiohttp import web
from jinja2 import Environment, PackageLoader, select_autoescape, FileSystemLoader
from pathlib import Path

THIS_PATH = Path(__file__).parent.absolute()

# 1. Configure the template directory
env = Environment(loader=FileSystemLoader(THIS_PATH/"templates"))


def render_page_tree(request, path):
    content = request.app["content"]
    # Try to find the content
    template = env.get_template("landing.html")
    data = {
            "children": [c.name() for c in content.children()],
            "entries": [c.name() for c in content.entries()],
        }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
 

def landing(request) -> web.Response:
    return render_page_tree(request, "")
    template = env.get_template("landing.html")
    data = { }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
 
def page_tree(request) -> web.Response:
    return render_page_tree(request, path = request.path)
    template = env.get_template("landing.html")
    data = { }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
