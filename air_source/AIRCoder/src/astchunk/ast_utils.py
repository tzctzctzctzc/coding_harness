import tree_sitter as ts
from tree_sitter import Query, QueryCursor
from collections import defaultdict
import tree_sitter_c_sharp as tscsharp
import tree_sitter_java as tsjava
import tree_sitter_python as tspython
import tree_sitter_typescript as tstypescript

class DataFlowExtractor:
    def __init__(self, language):
        self.language = language
        if self.language == "python":
            self.ts_lang = ts.Language(tspython.language())
        elif self.language == "java":
            self.ts_lang = ts.Language(tsjava.language())
        elif self.language == "csharp":
            self.ts_lang = ts.Language(tscsharp.language())
        elif self.language == "typescript":
            self.ts_lang = ts.Language(tstypescript.language_tsx())
        else:
            raise ValueError(f"Unsupported Programming Language: {self.language}!")
        self.parser = ts.Parser(self.ts_lang)

    def extract(self, code: str):
        root_node = self.parser.parse(code.encode()).root_node

        # find last few variables
        id_query = Query(self.ts_lang, "(identifier) @id")
        id_query_cursor = QueryCursor(id_query)
        captures = id_query_cursor.captures(root_node)
        ids = [c for c in captures["id"]] if "id" in captures.keys() else []

        if len(ids) == 0:
            return None

        ids = sorted(ids, key=lambda x: x.end_point)
        last_row = ids[-1].end_point.row
        ids = [i for i in ids if i.end_point.row == last_row]
        ids_text = [i.text for i in ids]

        # find df context from assignments
        query = Query(self.ts_lang, "(assignment left: (identifier) @left_id)")
        query_cursor = QueryCursor(query)

        captures = query_cursor.captures(root_node)
        left_ids = [c for c in captures["left_id"]] if "left_id" in captures.keys() else []
        left_ids = sorted(left_ids, key=lambda x: x.end_point)

        # keep first assignment if two or more assignemnts were found
        left_ids_map = defaultdict(list)
        for i in left_ids:
            if i.text in ids_text:
                left_ids_map[i.text.decode()].append(i)
        left_ids = [v[0] for v in left_ids_map.values()]

        result = []

        for i in left_ids:
            next_sib = i.next_named_sibling
            # print(next_sib, next_sib.text.decode())
            for child in next_sib.children:
                if child.type == "identifier":
                    next_sib = child
                    break

            result.append([i.text.decode(), next_sib.text.decode()])

        # find df context from import
        query = Query(self.ts_lang, "((import_statement) @import)\n((import_from_statement) @import_from)")
        query_cursor = QueryCursor(query)
        import_ids = {}

        captures = query_cursor.captures(root_node)
        for k, v in captures.items():
            for c in v:
                ids = id_query_cursor.captures(c)
                for i in ids["id"]:
                    import_ids[i.text.decode()] = c.text.decode()

        for i in ids_text:
            i = i.decode()
            if i in import_ids.keys():
                result.append([import_ids[i], i])

        # find df context from inheritance
        query = Query(
            self.ts_lang,
            """
(class_definition
  superclasses: (argument_list
    (identifier) @superclass_name
  )
)""",
        )
        query_cursor = QueryCursor(query)
        captures = query_cursor.captures(root_node)
        if "superclass_name" in captures.keys():
            for c in captures["superclass_name"]:
                result.append(["", c.text.decode()])

        return result
