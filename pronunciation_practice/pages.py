
from aiohttp import web
from jinja2 import Environment, PackageLoader, select_autoescape, FileSystemLoader
from pathlib import Path

THIS_PATH = Path(__file__).parent.absolute()

# 1. Configure the template directory
env = Environment(loader=FileSystemLoader(THIS_PATH/"templates"))


def render_page_tree(request, path):
    content = request.app["content"]
    # Perform the lookup.
    if path: # /tree/test
        chunked = path.split("/")
        # Drop the empty one at the start?
        chunked = [a for a in chunked  if a]
        # Drop the tree
        if chunked[0] == "tree":
            chunked = chunked[1:]
        print(chunked) # Now holds ["test"]
        while chunked:
            found = False
            for c in content.children():
                if c.name() == chunked[0]:
                    found = True
                    if chunked:
                        chunked = chunked[1:]
                    content = c
                    print("breaking")
                    break
            if not found:
                raise web.HTTPNotFound(text=f"Item {chunked[0]} not found")
            
    # Try to find the content
    template = env.get_template("landing.html")
    data = {
            "children": [c.name() for c in content.children()],
            "entries": [c.name() for c in content.entries()],
            "path_here": str(path).replace("/tree/",""),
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
 
def page_entry(request) -> web.Response:
    raise web.HTTPNotFound(text=f"yay   found")
    return render_page_tree(request, path = request.path)
    template = env.get_template("landing.html")
    data = { }
    rendered_output = template.render(data)
    return web.Response(text=rendered_output, content_type = "text/html")
