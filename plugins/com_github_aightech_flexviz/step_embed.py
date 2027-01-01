"""Copies the solids of an existing STEP file into the file being written."""


class StepEmbedder:
    """File-embedding part of StepWriter."""

    def embed_step_file(self, step_path):
        """
        Parse a STEP file and embed its entities with renumbered IDs.

        Finds all MANIFOLD_SOLID_BREP entities in the file and returns
        their new IDs. Entity IDs are renumbered to avoid conflicts.

        Args:
            step_path: path to a .step/.stp file

        Returns:
            list of MANIFOLD_SOLID_BREP entity IDs in our numbering,
            or None if parsing fails
        """
        import re

        try:
            with open(step_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception:
            return None

        # Extract DATA section
        data_match = re.search(r'\bDATA\s*;(.*?)\bENDSEC\s*;', content, re.DOTALL)
        if not data_match:
            return None

        data_section = data_match.group(1)

        # Parse entities: #id = ENTITY_TEXT ;
        # Handle multi-line entities by joining everything first
        entity_pattern = re.compile(r'#(\d+)\s*=\s*(.*?)\s*;', re.DOTALL)

        old_entities = {}  # old_id -> entity_text
        for m in entity_pattern.finditer(data_section):
            old_id = int(m.group(1))
            text = m.group(2).strip()
            # Collapse internal whitespace
            text = re.sub(r'\s+', ' ', text)
            old_entities[old_id] = text

        if not old_entities:
            return None

        # Filter out product/context/representation entities — we only want geometry
        skip_prefixes = (
            'APPLICATION_CONTEXT', 'APPLICATION_PROTOCOL',
            'PRODUCT_CONTEXT', 'PRODUCT_DEFINITION', 'PRODUCT(',
            'SHAPE_DEFINITION', 'SHAPE_REPRESENTATION',
            'ADVANCED_BREP_SHAPE_REPRESENTATION',
            'MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION',
            'STYLED_ITEM', 'PRESENTATION_STYLE',
            'SURFACE_STYLE', 'FILL_AREA_STYLE', 'COLOUR_RGB',
            'CURVE_STYLE', 'DRAUGHTING',
            'REPRESENTATION_CONTEXT', 'GLOBAL_UNCERTAINTY',
            'GLOBAL_UNIT', 'LENGTH_UNIT', 'PLANE_ANGLE_UNIT',
            'SOLID_ANGLE_UNIT', 'NAMED_UNIT', 'SI_UNIT',
            'LENGTH_MEASURE', 'PLANE_ANGLE_MEASURE',
            'SOLID_ANGLE_MEASURE', 'UNCERTAINTY_MEASURE',
            'GEOMETRIC_REPRESENTATION_CONTEXT',
            '( GEOMETRIC_REPRESENTATION_CONTEXT',
            '(GEOMETRIC_REPRESENTATION_CONTEXT',
            'PRODUCT_DEFINITION_FORMATION',
            'OVER_RIDING_STYLED_ITEM',
            'PRESENTATION_LAYER',
            'REPRESENTATION_RELATIONSHIP',
            'ITEM_DEFINED_TRANSFORMATION',
            'CONTEXT_DEPENDENT_SHAPE_REPRESENTATION',
        )

        # Also skip compound entities that start with ( and contain context types
        geom_entities = {}
        for old_id, text in old_entities.items():
            skip = False
            # Check plain entity names
            for prefix in skip_prefixes:
                if text.startswith(prefix):
                    skip = True
                    break
            # Check compound entities like (LENGTH_UNIT()...)
            if not skip and text.startswith('('):
                inner = text.upper()
                if any(kw in inner for kw in [
                    'LENGTH_UNIT', 'PLANE_ANGLE_UNIT', 'SOLID_ANGLE_UNIT',
                    'NAMED_UNIT', 'SI_UNIT', 'REPRESENTATION_CONTEXT',
                    'GLOBAL_UNCERTAINTY', 'GLOBAL_UNIT',
                ]):
                    skip = True
            if not skip:
                geom_entities[old_id] = text

        if not geom_entities:
            return None

        # Build ID mapping: old_id -> new_id
        id_map = {}
        for old_id in sorted(geom_entities.keys()):
            id_map[old_id] = self._next_id
            self._next_id += 1

        # Renumber references in entity text
        def renumber_refs(text):
            def replace_ref(m):
                old_ref = int(m.group(1))
                if old_ref in id_map:
                    return f'#{id_map[old_ref]}'
                # Reference to a skipped entity — should not happen for geometry
                return m.group(0)
            return re.sub(r'#(\d+)', replace_ref, text)

        # Add renumbered entities
        brep_ids = []
        for old_id in sorted(geom_entities.keys()):
            new_id = id_map[old_id]
            new_text = renumber_refs(geom_entities[old_id])
            self._entities.append((new_id, new_text))
            if geom_entities[old_id].startswith('MANIFOLD_SOLID_BREP'):
                brep_ids.append(new_id)

        return brep_ids if brep_ids else None
