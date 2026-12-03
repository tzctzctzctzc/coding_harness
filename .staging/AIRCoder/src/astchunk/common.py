import tree_sitter as ts

class TreeSitterDefs:
    def __init__(self, lang):
        self.lang = lang
        assert lang in ['python', 'java', 'csharp', 'typescript']

    def cls_def(self):
        if self.lang == 'python':
            return "class_definition"
        
        if self.lang == 'java':
            return 'class_declaration'
        
        if self.lang == 'csharp':
            return 'namespace_declaration'
        
        if self.lang == 'typescript':
            return 'export_statement'
    
    def fn_def(self):
        if self.lang == 'python':
            return 'function_definition'
        
        if self.lang == 'java':
            return 'method_declaration'
        
        if self.lang == 'typescript':
            return 'export_statement'
        
        if self.lang == 'csharp':
            return 'class_declaration'
        

def extract_definitions(node: ts.Node, lang: str):
    classes = []
    functions = []
    ts_defs = TreeSitterDefs(lang)

    def traverse(current_node):
        if current_node.type == ts_defs.cls_def():
            classes.append(current_node.text.decode("utf8").split("\n")[0])
        elif current_node.type == ts_defs.fn_def():
            functions.append(current_node.text.decode("utf8").split("\n")[0])

        for child in current_node.children:
            traverse(child)

    traverse(node)

    return {"classes": classes, "functions": functions}
        