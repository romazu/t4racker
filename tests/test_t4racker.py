"""
Comprehensive test suite for TTTTracker

Test Categories:
1. Basic Tracking - primitives, containers, structs, field filtering
2. Container Operations - dict, set, list mutations
3. Nested Structures - deep nesting, mixed types
4. Step Recording - paths, operations, ordering
5. Snapshots - capture, content, timing
6. Serialization - to_dict, JSON roundtrip
7. Replayer - state reconstruction, forward/backward
8. Edge Cases - empty values, None, idempotency
"""

import dataclasses
import json
import unittest
from collections import namedtuple

from t4racker import TTTTracker, OpType, TrackReplayer


# Test fixtures
@dataclasses.dataclass
class SimpleStruct:
    value: int
    name: str


@dataclasses.dataclass
class NestedStruct:
    data: SimpleStruct
    items: list


@dataclasses.dataclass
class ComplexStruct:
    nested: NestedStruct
    mapping: dict
    tags: set


class SampleApp:
    """Test application class with various field types"""

    def __init__(self):
        self.counter = 0
        self.name = "test"
        self.items = []
        self.mapping = {}
        self.tags = set()


# ============================================================
# 1. BASIC TRACKING TESTS
# ============================================================

class TestBasicTracking(unittest.TestCase):
    """Test basic tracking functionality"""

    def test_track_primitive_fields(self):
        """Test tracking primitive field changes"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter', 'name'])

        app.counter = 10
        app.name = "updated"

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('counter',))
        self.assertEqual(tracker.steps[0].forward.value, 10)
        self.assertEqual(tracker.steps[1].path, ('name',))
        self.assertEqual(tracker.steps[1].forward.value, "updated")

    def test_track_with_field_filtering(self):
        """Test that only specified fields are tracked"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])

        app.counter = 5
        app.name = "ignored"  # Should not be tracked

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('counter',))

    def test_track_struct_field(self):
        """Test tracking struct instance field"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = SimpleStruct(10, "test")

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Modify nested struct field
        app.data.value = 20
        app.data.name = "updated"

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('data', 'value'))
        self.assertEqual(tracker.steps[1].path, ('data', 'name'))

    def test_track_container_fields(self):
        """Test tracking container field changes"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['items', 'mapping', 'tags'])

        app.items.append('a')
        app.mapping['key'] = 'value'
        app.tags.add('tag1')

        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.LIST_APPEND)
        self.assertEqual(tracker.steps[1].forward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[2].forward.op_type, OpType.SET_ADD)


# ============================================================
# 2. CONTAINER OPERATION TESTS
# ============================================================

class TestContainerOperations(unittest.TestCase):
    """Test tracked container operations"""

    def test_tracked_dict_setitem(self):
        """Test TrackedDict __setitem__ records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        app.data['key1'] = 'value1'
        app.data['key2'] = 'value2'
        app.data['key1'] = 'updated'  # Update existing

        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.steps[0].path, ('data', 'key1'))
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].forward.value, 'value1')

    def test_tracked_dict_delitem(self):
        """Test TrackedDict __delitem__ records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {'key1': 'value1'}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        del app.data['key1']

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('data', 'key1'))
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.DEL_ITEM)
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].backward.value, 'value1')

    def test_tracked_set_add(self):
        """Test TrackedSet add records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.tags = set()

        app = App()
        tracker.track(app, tracked_fields=['tags'])

        app.tags.add('tag1')
        app.tags.add('tag2')
        app.tags.add('tag1')  # Add duplicate

        # All add() calls create steps, but duplicate has no backward op
        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.SET_ADD)
        self.assertEqual(tracker.steps[0].forward.value, 'tag1')
        self.assertIsNotNone(tracker.steps[0].backward)  # First add has backward
        self.assertIsNone(tracker.steps[2].backward)  # Duplicate add has no backward

    def test_tracked_set_remove_and_discard(self):
        """Test TrackedSet remove and discard"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.tags = {'tag1', 'tag2'}

        app = App()
        tracker.track(app, tracked_fields=['tags'])

        app.tags.remove('tag1')
        app.tags.discard('tag2')
        app.tags.discard('nonexistent')  # discard is safe, no error

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.SET_REMOVE)
        self.assertEqual(tracker.steps[1].forward.op_type, OpType.SET_REMOVE)

    def test_tracked_list_append(self):
        """Test TrackedList append records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = []

        app = App()
        tracker.track(app, tracked_fields=['items'])

        app.items.append('a')
        app.items.append('b')

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.LIST_APPEND)
        self.assertEqual(tracker.steps[0].forward.value, 'a')
        self.assertEqual(tracker.steps[0].path, ('items',))

    def test_tracked_list_pop(self):
        """Test TrackedList pop records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = ['a', 'b', 'c']

        app = App()
        tracker.track(app, tracked_fields=['items'])

        popped = app.items.pop()

        self.assertEqual(popped, 'c')
        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.LIST_POP)
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.LIST_APPEND)
        self.assertEqual(tracker.steps[0].backward.value, 'c')

    def test_tracked_list_setitem(self):
        """Test TrackedList __setitem__ records steps"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = ['a', 'b', 'c']

        app = App()
        tracker.track(app, tracked_fields=['items'])

        app.items[1] = 'B'

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('items', 1))
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].forward.value, 'B')
        self.assertEqual(tracker.steps[0].backward.value, 'b')

    def test_containers_wrap_initial_values(self):
        """Test that containers wrap existing nested values during initialization"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {
                    'nested_list': [1, 2, 3],
                    'nested_dict': {'x': 10}
                }

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Modify nested structures
        app.data['nested_list'].append(4)
        app.data['nested_dict']['y'] = 20

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('data', 'nested_list'))
        self.assertEqual(tracker.steps[1].path, ('data', 'nested_dict', 'y'))


# ============================================================
# 3. NESTED STRUCTURE TESTS
# ============================================================

class TestNestedStructures(unittest.TestCase):
    """Test deeply nested and mixed container structures"""

    def test_list_of_structs(self):
        """Test tracking list containing structs"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = [
                    SimpleStruct(1, 'first'),
                    SimpleStruct(2, 'second')
                ]

        app = App()
        tracker.track(app, tracked_fields=['items'])

        # Modify struct in list
        app.items[0].value = 10
        app.items[1].name = 'updated'

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('items', 0, 'value'))
        self.assertEqual(tracker.steps[1].path, ('items', 1, 'name'))

    def test_dict_of_structs(self):
        """Test tracking dict containing structs"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.nodes = {
                    'a': SimpleStruct(1, 'node_a'),
                    'b': SimpleStruct(2, 'node_b')
                }

        app = App()
        tracker.track(app, tracked_fields=['nodes'])

        app.nodes['a'].value = 100
        app.nodes['b'].name = 'updated_b'

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('nodes', 'a', 'value'))
        self.assertEqual(tracker.steps[1].path, ('nodes', 'b', 'name'))

    def test_struct_with_nested_containers(self):
        """Test struct containing nested containers"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = NestedStruct(
                    data=SimpleStruct(1, 'test'),
                    items=['a', 'b', 'c']
                )

        app = App()
        tracker.track(app, tracked_fields=['data'])

        app.data.data.value = 10
        app.data.items.append('d')

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('data', 'data', 'value'))
        self.assertEqual(tracker.steps[1].path, ('data', 'items'))

    def test_deep_nesting(self):
        """Test deeply nested structures (3+ levels)"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.root = ComplexStruct(
                    nested=NestedStruct(
                        data=SimpleStruct(1, 'deep'),
                        items=[10, 20]
                    ),
                    mapping={'x': [1, 2, 3]},
                    tags={'tag1'}
                )

        app = App()
        tracker.track(app, tracked_fields=['root'])

        # Deep mutations
        app.root.nested.data.value = 999
        app.root.nested.items.append(30)
        app.root.mapping['x'].append(4)
        app.root.tags.add('tag2')

        self.assertEqual(len(tracker.steps), 4)
        self.assertEqual(tracker.steps[0].path, ('root', 'nested', 'data', 'value'))
        self.assertEqual(tracker.steps[1].path, ('root', 'nested', 'items'))
        self.assertEqual(tracker.steps[2].path, ('root', 'mapping', 'x'))
        self.assertEqual(tracker.steps[3].path, ('root', 'tags'))

    def test_mixed_container_types(self):
        """Test combinations of dict, set, list with structs"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {
                    'list_field': [1, 2],
                    'dict_field': {'nested': 'value'},
                    'set_field': {10, 20}
                }

        app = App()
        tracker.track(app, tracked_fields=['data'])

        app.data['list_field'].append(3)
        app.data['dict_field']['new_key'] = 'new'
        app.data['set_field'].add(30)

        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.steps[0].path, ('data', 'list_field'))
        self.assertEqual(tracker.steps[1].path, ('data', 'dict_field', 'new_key'))
        self.assertEqual(tracker.steps[2].path, ('data', 'set_field'))


# ============================================================
# 4. SNAPSHOT TESTS
# ============================================================

class TestSnapshots(unittest.TestCase):
    """Test snapshot capture and management"""

    def test_capture_initial_snapshot(self):
        """Test capturing initial state snapshot"""
        tracker = TTTTracker()

        app = SampleApp()
        app.counter = 10
        app.name = "initial"

        tracker.track(app, tracked_fields=['counter', 'name'])
        tracker.capture_snapshot('init')

        self.assertEqual(len(tracker.snapshots), 1)
        self.assertEqual(tracker.snapshots[0].name, 'init')
        self.assertEqual(tracker.snapshots[0].step_idx, 0)
        self.assertEqual(tracker.snapshots[0].state['counter'], 10)
        self.assertEqual(tracker.snapshots[0].state['name'], 'initial')

    def test_capture_multiple_snapshots(self):
        """Test capturing snapshots at different points"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])
        tracker.capture_snapshot('start')

        app.counter = 5
        tracker.capture_snapshot('checkpoint_1')

        app.counter = 10
        app.counter = 15
        tracker.capture_snapshot('end')

        self.assertEqual(len(tracker.snapshots), 3)
        self.assertEqual(tracker.snapshots[0].step_idx, 0)
        self.assertEqual(tracker.snapshots[1].step_idx, 1)
        self.assertEqual(tracker.snapshots[2].step_idx, 3)

    def test_snapshot_tracks_step_index(self):
        """Test that snapshots record correct step index"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter', 'name'])

        app.counter = 1
        app.counter = 2
        snapshot1 = tracker.capture_snapshot('mid')
        app.counter = 3

        self.assertEqual(snapshot1.step_idx, 2)
        self.assertEqual(len(tracker.steps), 3)

    def test_snapshot_error_without_tracked_object(self):
        """Test that capture_snapshot raises error if no object tracked"""
        tracker = TTTTracker()

        with self.assertRaises(ValueError):
            tracker.capture_snapshot('error')


# ============================================================
# 5. REPLAYER TESTS
# ============================================================

class TestReplayer(unittest.TestCase):
    """Test state reconstruction via TrackReplayer"""

    def test_load_from_dict(self):
        """Test creating replayer from serialized tracker"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])
        tracker.capture_snapshot('init')

        app.counter = 5
        app.counter = 10

        # Serialize and load
        data = tracker.to_dict()
        replayer = TrackReplayer(data)

        self.assertEqual(len(replayer.steps), 2)
        self.assertEqual(len(replayer.snapshots), 1)

    def test_state_reconstruction_forward(self):
        """Test forward state reconstruction"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter', 'name'])
        tracker.capture_snapshot('init')

        # Step 0: counter = 1
        app.counter = 1
        # Step 1: name = "first"
        app.name = "first"
        # Step 2: counter = 2
        app.counter = 2
        # Step 3: name = "second"
        app.name = "second"

        # Load and reconstruct
        replayer = TrackReplayer(tracker.to_dict())

        # state_at(0) = after step 0
        state_0 = replayer.state_at(0)
        self.assertEqual(state_0['counter'], 1)
        self.assertEqual(state_0['name'], "test")  # From init snapshot

        # state_at(1) = after step 1
        state_1 = replayer.state_at(1)
        self.assertEqual(state_1['counter'], 1)
        self.assertEqual(state_1['name'], "first")

        # state_at(3) = after step 3 (final)
        state_3 = replayer.state_at(3)
        self.assertEqual(state_3['counter'], 2)
        self.assertEqual(state_3['name'], "second")

    def test_state_reconstruction_with_containers(self):
        """Test reconstruction with container types"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = []
                self.tags = set()

        app = App()
        tracker.track(app, tracked_fields=['items', 'tags'])
        tracker.capture_snapshot('init')

        app.items.append('a')
        app.items.append('b')
        app.tags.add('tag1')

        replayer = TrackReplayer(tracker.to_dict())

        state_1 = replayer.state_at(1)
        self.assertEqual(state_1['items'], ['a', 'b'])

        state_2 = replayer.state_at(2)
        self.assertIn('tag1', state_2['tags'])

    def test_reconstruction_uses_snapshots(self):
        """Test that replayer uses snapshots for optimization"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])
        tracker.capture_snapshot('start')

        # Many mutations
        for i in range(100):
            app.counter = i

        tracker.capture_snapshot('checkpoint')

        # More mutations
        for i in range(100, 150):
            app.counter = i

        replayer = TrackReplayer(tracker.to_dict())

        # Reconstruct near checkpoint - should use snapshot
        state = replayer.state_at(110)
        self.assertEqual(state['counter'], 110)

    def test_json_serialization_roundtrip(self):
        """Test full JSON serialization and deserialization"""
        tracker = TTTTracker()

        app = SampleApp()
        app.items = [1, 2, 3]
        app.tags = {'a', 'b'}

        tracker.track(app, tracked_fields=['items', 'tags'])
        tracker.capture_snapshot('init')

        app.items.append(4)
        app.tags.add('c')

        # Serialize to JSON string and back
        json_str = json.dumps(tracker.to_dict())
        loaded_data = json.loads(json_str)

        replayer = TrackReplayer(loaded_data)

        self.assertEqual(len(replayer.steps), 2)
        final_state = replayer.state_at(1)
        self.assertIn('c', final_state['tags'])

    def test_reconstruction_without_snapshot_raises_error(self):
        """Test that reconstruction without any snapshot raises ValueError"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.counter = 0
                self.items = []

        app = App()
        tracker.track(app, tracked_fields=['counter', 'items'])
        # NOTE: No snapshot captured - should raise error during replay

        # Perform operations
        app.counter = 5
        app.items.append('first')

        # Serialize (no snapshots in the data)
        data = tracker.to_dict()
        self.assertEqual(len(data['snapshots']), 0)  # Verify no snapshots

        # Load replayer
        replayer = TrackReplayer(data)

        # Attempting to reconstruct should raise ValueError
        with self.assertRaises(ValueError) as cm:
            replayer.state_at(0)

        self.assertIn("No suitable snapshot found", str(cm.exception))
        self.assertIn("At least one snapshot must be captured", str(cm.exception))

    def test_dict_with_none_values(self):
        """Test that dict operations with None values are correctly tracked and replayed"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {'a': 1, 'b': 2}

        app = App()
        tracker.track(app, tracked_fields=['data'])
        tracker.capture_snapshot('initial')

        # Set a key to None (not delete it)
        app.data['a'] = None
        # Add a new key with None value
        app.data['c'] = None
        # Update None to a value
        app.data['a'] = 10

        # Check steps recorded correctly
        self.assertEqual(len(tracker.steps), 3)

        # Step 0: a = None (was 1)
        self.assertEqual(tracker.steps[0].forward.value, None)
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].backward.value, 1)

        # Step 1: c = None (new key)
        self.assertEqual(tracker.steps[1].forward.value, None)
        self.assertEqual(tracker.steps[1].backward.op_type, OpType.DEL_ITEM)

        # Step 2: a = 10 (was None)
        self.assertEqual(tracker.steps[2].forward.value, 10)
        self.assertEqual(tracker.steps[2].backward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[2].backward.value, None)

        # Test forward replay
        replayer = TrackReplayer(tracker.to_dict())

        state_0 = replayer.state_at(0)
        self.assertEqual(state_0['data']['a'], None)
        self.assertEqual(state_0['data']['b'], 2)

        state_2 = replayer.state_at(2)
        self.assertEqual(state_2['data']['a'], 10)
        self.assertEqual(state_2['data']['b'], 2)
        self.assertEqual(state_2['data']['c'], None)

        # Test backward replay
        backward_state = json.loads(json.dumps(state_2))
        backward_state = replayer._from_json(backward_state)

        # Apply all steps backward
        for step in reversed(replayer.steps):
            replayer._apply_step(backward_state, step, reverse=True)

        # Should match initial snapshot
        initial_snapshot = replayer.snapshots[0]['state']
        self.assertEqual(backward_state['data'], initial_snapshot['data'])


# ============================================================
# 6. EDGE CASE TESTS
# ============================================================

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and special scenarios"""

    def test_empty_containers(self):
        """Test tracking empty containers"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = []
                self.mapping = {}
                self.tags = set()

        app = App()
        tracker.track(app, tracked_fields=['items', 'mapping', 'tags'])

        # Mutations on empty containers
        app.items.append('first')
        app.mapping['key'] = 'value'
        app.tags.add('tag')

        self.assertEqual(len(tracker.steps), 3)

    def test_none_values(self):
        """Test handling None values"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.value = None

        app = App()
        tracker.track(app, tracked_fields=['value'])

        app.value = 10
        app.value = None

        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].forward.value, 10)
        self.assertIsNone(tracker.steps[1].forward.value)

    def test_already_tracked_object_idempotent(self):
        """Test that tracking an already tracked object is idempotent"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])

        # Track again - should be no-op
        tracker.track(app, tracked_fields=['counter'])

        app.counter = 5

        # Should only have 1 step, not 2
        self.assertEqual(len(tracker.steps), 1)

    def test_untracked_field_mutations_not_recorded(self):
        """Test that mutations to untracked fields are not recorded"""
        tracker = TTTTracker()

        app = SampleApp()
        tracker.track(app, tracked_fields=['counter'])

        app.counter = 5  # Tracked
        app.name = "ignored"  # Not tracked
        app.items.append('ignored')  # Not tracked

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('counter',))

    def test_callable_objects_not_wrapped(self):
        """Test that callable objects are not wrapped"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = None

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Try to set a function - should not wrap (would raise ValueError)
        def some_function():
            pass

        with self.assertRaises(ValueError):
            app.data = some_function

    def test_nested_struct_all_fields_tracked(self):
        """Test that nested structs have all fields tracked by default"""
        tracker = TTTTracker()

        @dataclasses.dataclass
        class Inner:
            x: int
            y: int
            z: int

        class App:
            def __init__(self):
                self.data = Inner(1, 2, 3)

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # All fields of Inner should be tracked
        app.data.x = 10
        app.data.y = 20
        app.data.z = 30

        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.steps[2].path, ('data', 'z'))

    def test_list_with_initial_structs(self):
        """Test list initialized with structs tracks correctly"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = [
                    SimpleStruct(1, 'a'),
                    SimpleStruct(2, 'b')
                ]

        app = App()
        tracker.track(app, tracked_fields=['items'])

        # Initial structs should be wrapped
        app.items[0].value = 100

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('items', 0, 'value'))

    def test_frozen_dataclass_treated_as_primitive(self):
        """Test that frozen dataclasses are treated as immutable primitives"""
        tracker = TTTTracker()

        @dataclasses.dataclass(frozen=True)
        class FrozenData:
            x: int
            y: int

        class App:
            def __init__(self):
                self.data = FrozenData(10, 20)

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Replace entire frozen dataclass (should track the replacement)
        app.data = FrozenData(30, 40)

        # Only 1 step - replacing the frozen object itself
        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('data',))

        # The frozen dataclass is treated as a value, not tracked internally
        # So we can't mutate its fields (which is correct - it's frozen!)

    def test_namedtuple_treated_as_primitive(self):
        """Test that namedtuples are treated as immutable primitives"""

        tracker = TTTTracker()

        Point = namedtuple('Point', ['x', 'y'])

        class App:
            def __init__(self):
                self.position = Point(10, 20)

        app = App()
        tracker.track(app, tracked_fields=['position'])

        # Replace entire namedtuple (should track the replacement)
        app.position = Point(30, 40)

        # Only 1 step - replacing the namedtuple itself
        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('position',))
        # Namedtuples serialize as lists
        self.assertEqual(tracker.steps[0].forward.value, [30, 40])

        # The namedtuple is treated as a value, not tracked internally
        # (namedtuples are immutable anyway)

    def test_frozen_dataclass_serialization(self):
        """Test that frozen dataclasses serialize correctly as values"""
        tracker = TTTTracker()

        @dataclasses.dataclass(frozen=True)
        class Edge:
            start: int
            end: int

        @dataclasses.dataclass(frozen=True)
        class Ear:
            b: Edge

        class App:
            def __init__(self):
                self.data = None

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Frozen dataclasses as values should work
        app.data = Ear(Edge(5, 6))

        # Should track the assignment
        self.assertEqual(len(tracker.steps), 1)

        # Values should serialize correctly (nested frozen dataclasses)
        first_value = tracker.steps[0].forward.value
        self.assertEqual(first_value, {'b': {'start': 5, 'end': 6}})

        # Can serialize to JSON
        track_data = tracker.to_dict()
        json_str = json.dumps(track_data)  # Should not raise
        self.assertIsInstance(json_str, str)

    def test_frozen_dataclass_as_key_raises_error(self):
        """Test that frozen dataclasses as dict keys raise TypeError"""
        tracker = TTTTracker()

        @dataclasses.dataclass(frozen=True)
        class Edge:
            start: int
            end: int

        class App:
            def __init__(self):
                self.edge_map = {}

        app = App()
        tracker.track(app, tracked_fields=['edge_map'])

        # Add frozen dataclass as key - should raise immediately
        with self.assertRaises(TypeError) as cm:
            app.edge_map[Edge(1, 2)] = "value"

        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("Edge", str(cm.exception))

    def test_non_primitive_in_set_raises_error(self):
        """Test that non-primitive values in sets raise TypeError during serialization"""
        to_json = TTTTracker().to_json

        @dataclasses.dataclass(frozen=True)
        class Tag:
            name: str

        # Create a set with non-primitive value
        test_set = {Tag('test')}

        # Serialization should raise TypeError (set items become dict keys)
        with self.assertRaises(TypeError) as cm:
            to_json(test_set)

        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("Tag", str(cm.exception))

    def test_dict_add_new_key(self):
        """Test adding new dict key records correct backward op"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        app.data['new_key'] = 'value'

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].path, ('data', 'new_key'))
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].forward.value, 'value')
        # Backward should be DEL_ITEM (no old value)
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.DEL_ITEM)
        self.assertIsNone(tracker.steps[0].backward.value)

    def test_dict_update_existing_key(self):
        """Test updating existing dict key records correct backward op"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {'key': 'old_value'}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        app.data['key'] = 'new_value'

        self.assertEqual(len(tracker.steps), 1)
        self.assertEqual(tracker.steps[0].forward.value, 'new_value')
        # Backward should be SET_ITEM with old value
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.SET_ITEM)
        self.assertEqual(tracker.steps[0].backward.value, 'old_value')

    def test_int_dict_keys_no_duplicates_after_replay(self):
        """Test that int dict keys don't create duplicates after snapshot+replay"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {1: 'a', 2: 'b', 3: 'c'}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Capture snapshot with int keys
        tracker.capture_snapshot('initial')

        # Modify some entries (these will be in steps)
        app.data[2] = 'B'  # Update existing
        app.data[4] = 'D'  # Add new

        track_data = tracker.to_dict()

        # Replay
        replayer = TrackReplayer(track_data)
        final_state = replayer.state_at(len(replayer.steps) - 1)

        final_state_json_str = json.dumps(final_state["data"])
        num_key_2_occurences = final_state_json_str.count('"2":')
        self.assertEqual(num_key_2_occurences, 1)  # no duplicate key due int -> str conversion

    def test_dict_keys_converted_to_strings_in_paths(self):
        """Test that dict keys are converted to strings in step paths"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Add entries with int keys
        app.data[1] = 'a'
        app.data[2] = 'b'

        # Check that paths contain string keys, not int keys
        self.assertEqual(len(tracker.steps), 2)
        self.assertEqual(tracker.steps[0].path, ('data', '1'))  # '1' not 1
        self.assertEqual(tracker.steps[1].path, ('data', '2'))  # '2' not 2

    def test_list_indices_remain_ints_in_paths(self):
        """Test that list indices remain as ints in step paths"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = []

        app = App()
        tracker.track(app, tracked_fields=['items'])

        # Add items
        app.items.append('a')
        app.items.append('b')
        app.items[0] = 'A'  # Update first item

        # Check paths
        # First two steps are appends (path is just the list container)
        self.assertEqual(tracker.steps[0].path, ('items',))
        self.assertEqual(tracker.steps[1].path, ('items',))
        # Third step is setitem (path includes index)
        self.assertEqual(tracker.steps[2].path, ('items', 0))  # 0 as int, not '0'

    def test_nested_dicts_with_int_keys(self):
        """Test nested dicts with int keys get converted properly"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {1: {10: 'a', 20: 'b'}}

        app = App()
        tracker.track(app, tracked_fields=['data'])
        tracker.capture_snapshot('initial')

        # Modify nested dict
        app.data[1][10] = 'A'
        app.data[1][30] = 'C'

        # Check paths have string keys at all levels
        # Step 0: modify data[1][10]
        self.assertEqual(tracker.steps[0].path, ('data', '1', '10'))
        # Step 1: add data[1][30]
        self.assertEqual(tracker.steps[1].path, ('data', '1', '30'))

        # Replay and verify no duplicates
        replayer = TrackReplayer(tracker.to_dict())
        final_state = replayer.state_at(len(replayer.steps) - 1)

        final_json = json.dumps(final_state)
        # Each key should appear exactly once
        self.assertEqual(final_json.count('"1":'), 1)
        self.assertEqual(final_json.count('"10":'), 1)
        self.assertEqual(final_json.count('"30":'), 1)

    def test_mixed_dict_and_list_paths(self):
        """Test paths with both dict keys (strings) and list indices (ints)"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.records = {1: ['a', 'b']}

        app = App()
        tracker.track(app, tracked_fields=['records'])

        # Modify list inside dict
        app.records[1][0] = 'A'

        # Path should have string '1' for dict key, int 0 for list index
        self.assertEqual(tracker.steps[0].path, ('records', '1', 0))
        self.assertIsInstance(tracker.steps[0].path[1], str)  # dict key
        self.assertIsInstance(tracker.steps[0].path[2], int)  # list index

    def test_none_as_dict_key_raises_error(self):
        """Test that None as dict key raises TypeError"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = {}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        # Try to use None as key - should raise TypeError
        with self.assertRaises(TypeError) as cm:
            app.data[None] = 'value'

        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("NoneType", str(cm.exception))

    def test_to_json_validates_dict_keys(self):
        """Test that to_json validates dict keys and rejects invalid types"""
        to_json = TTTTracker().to_json

        # Test with None key
        dict_with_none = {None: 'value', 'valid': 'data'}
        with self.assertRaises(TypeError) as cm:
            to_json(dict_with_none)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("NoneType", str(cm.exception))

        # Test with float key
        dict_with_float = {1.5: 'value', 'valid': 'data'}
        with self.assertRaises(TypeError) as cm:
            to_json(dict_with_float)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("float", str(cm.exception))

        # Test with bool key (ambiguous with int: True==1)
        dict_with_bool = {True: 'value', 'valid': 'data'}
        with self.assertRaises(TypeError) as cm:
            to_json(dict_with_bool)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("bool", str(cm.exception))

        # Test with valid keys (only str and int) - should convert to strings
        dict_valid = {1: 'a', 'key': 'b', 42: 'c'}
        result = to_json(dict_valid)
        self.assertIsInstance(result, dict)

        # Verify all keys are strings
        for key in result.keys():
            self.assertIsInstance(key, str)

        # Verify keys are converted to strings
        self.assertEqual(set(result.keys()), {'1', 'key', '42'})
        self.assertEqual(result['1'], 'a')
        self.assertEqual(result['key'], 'b')
        self.assertEqual(result['42'], 'c')

    def test_to_json_validates_set_items(self):
        """Test that to_json validates set items as dict keys (since they become keys in JSON)"""
        to_json = TTTTracker().to_json

        # Valid set with str and int - should work
        valid_set = {1, 2, 'a', 'b'}
        result = to_json(valid_set)
        self.assertEqual(result['__type__'], 'set')
        # All items should be converted to string keys
        self.assertIn('1', result)
        self.assertIn('2', result)
        self.assertIn('a', result)
        self.assertIn('b', result)

        # Set with bool - should fail (use False which != 1 or 2)
        set_with_bool = {1, 2, False}
        with self.assertRaises(TypeError) as cm:
            to_json(set_with_bool)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("bool", str(cm.exception))

        # Set with float - should fail
        set_with_float = {1, 2, 3.5}
        with self.assertRaises(TypeError) as cm:
            to_json(set_with_float)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("float", str(cm.exception))

        # Set with None - should fail
        set_with_none = {1, 2, None}
        with self.assertRaises(TypeError) as cm:
            to_json(set_with_none)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("NoneType", str(cm.exception))

    def test_tracked_set_validates_items(self):
        """Test that TrackedSet validates items as dict keys"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.tags = {1, 2, 'a'}

        app = App()
        tracker.track(app, tracked_fields=['tags'])

        # Valid items work
        app.tags.add(3)
        app.tags.add('b')
        self.assertEqual(len(tracker.steps), 2)

        # Bool should fail
        with self.assertRaises(TypeError) as cm:
            app.tags.add(True)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("bool", str(cm.exception))

        # Float should fail
        with self.assertRaises(TypeError) as cm:
            app.tags.add(3.5)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("float", str(cm.exception))

        # None should fail
        with self.assertRaises(TypeError) as cm:
            app.tags.add(None)
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("NoneType", str(cm.exception))

        # Test remove/discard also validate
        with self.assertRaises(TypeError) as cm:
            app.tags.remove(False)
        self.assertIn("No key converter", str(cm.exception))

        with self.assertRaises(TypeError) as cm:
            app.tags.discard(1.5)
        self.assertIn("No key converter", str(cm.exception))

    def test_tracked_set_rejects_invalid_initial_items(self):
        """Test that TrackedSet rejects invalid items during initialization"""
        tracker = TTTTracker()

        # Set with bool should fail during tracking (use False which != 1 or 2)
        class AppWithBool:
            def __init__(self):
                self.tags = {1, 2, False}

        app = AppWithBool()
        with self.assertRaises(TypeError) as cm:
            tracker.track(app, tracked_fields=['tags'])
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("bool", str(cm.exception))

        # Set with float should fail
        class AppWithFloat:
            def __init__(self):
                self.tags = {1, 2, 3.5}

        app2 = AppWithFloat()
        with self.assertRaises(TypeError) as cm:
            tracker.track(app2, tracked_fields=['tags'])
        self.assertIn("No key converter", str(cm.exception))
        self.assertIn("float", str(cm.exception))

    def test_list_clear(self):
        """Test that list.clear() is tracked correctly"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = [1, 2, 3, 4, 5]

        app = App()
        tracker.track(app, tracked_fields=['items'])
        tracker.capture_snapshot('initial')

        # Clear the list
        app.items.clear()

        # Should have one step for clear operation
        self.assertEqual(len(tracker.steps), 1)
        step = tracker.steps[0]
        self.assertEqual(step.path, ('items',))
        self.assertEqual(step.forward.op_type, OpType.LIST_CLEAR)
        self.assertIsNone(step.forward.value)
        self.assertEqual(step.backward.op_type, OpType.LIST_EXTEND)
        self.assertEqual(step.backward.value, [1, 2, 3, 4, 5])

        # List should be empty
        self.assertEqual(len(app.items), 0)

        # Test replay
        track_data = tracker.to_dict()
        replayer = TrackReplayer(track_data)
        final_state = replayer.state_at(0)
        self.assertEqual(final_state['items'], [])

    def test_list_extend(self):
        """Test that list.extend() is tracked correctly"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.items = [1, 2]

        app = App()
        tracker.track(app, tracked_fields=['items'])
        tracker.capture_snapshot('initial')

        # Extend the list
        app.items.extend([3, 4, 5])

        # Should have one step for extend operation
        self.assertEqual(len(tracker.steps), 1)
        step = tracker.steps[0]
        self.assertEqual(step.path, ('items',))
        self.assertEqual(step.forward.op_type, OpType.LIST_EXTEND)
        self.assertEqual(step.forward.value, [3, 4, 5])
        self.assertEqual(step.backward.op_type, OpType.LIST_POP)
        self.assertEqual(step.backward.value, 3)  # Pop 3 items

        # List should have 5 items
        self.assertEqual(len(app.items), 5)
        self.assertEqual(list(app.items), [1, 2, 3, 4, 5])

        # Test replay
        track_data = tracker.to_dict()
        replayer = TrackReplayer(track_data)
        final_state = replayer.state_at(0)
        self.assertEqual(final_state['items'], [1, 2, 3, 4, 5])

    def test_list_extend_with_nested_structures(self):
        """Test that list.extend() wraps nested structures correctly"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.groups = [[1, 2]]

        app = App()
        tracker.track(app, tracked_fields=['groups'])
        tracker.capture_snapshot('initial')

        # Extend with nested lists
        app.groups.extend([[3, 4], [5, 6]])

        # Verify nested lists are tracked
        self.assertEqual(len(app.groups), 3)
        self.assertEqual(list(app.groups[0]), [1, 2])
        self.assertEqual(list(app.groups[1]), [3, 4])
        self.assertEqual(list(app.groups[2]), [5, 6])

        # Modify a nested list to verify it's wrapped
        app.groups[1].append(99)

        # Should have 2 steps: extend and append
        self.assertEqual(len(tracker.steps), 2)

        # First step: extend
        self.assertEqual(tracker.steps[0].path, ('groups',))
        self.assertEqual(tracker.steps[0].forward.op_type, OpType.LIST_EXTEND)
        self.assertEqual(tracker.steps[0].forward.value, [[3, 4], [5, 6]])
        self.assertEqual(tracker.steps[0].backward.op_type, OpType.LIST_POP)
        self.assertEqual(tracker.steps[0].backward.value, 2)  # Pop 2 items

        # Second step: append to nested list at index 1
        self.assertEqual(tracker.steps[1].path, ('groups', 1))
        self.assertEqual(tracker.steps[1].forward.op_type, OpType.LIST_APPEND)
        self.assertEqual(tracker.steps[1].forward.value, 99)

    def test_list_clear_and_extend_sequence(self):
        """Test sequence of clear and extend operations"""
        tracker = TTTTracker()

        class App:
            def __init__(self):
                self.data = [1, 2, 3]

        app = App()
        tracker.track(app, tracked_fields=['data'])
        tracker.capture_snapshot('initial')

        # Clear then extend
        app.data.clear()
        app.data.extend([10, 20, 30, 40])

        # Should have 2 steps
        self.assertEqual(len(tracker.steps), 2)

        # Verify final state
        self.assertEqual(list(app.data), [10, 20, 30, 40])

        # Test replay
        track_data = tracker.to_dict()
        replayer = TrackReplayer(track_data)

        # After step 0 (clear)
        state_after_clear = replayer.state_at(0)
        self.assertEqual(state_after_clear['data'], [])

        # After step 1 (extend)
        state_after_extend = replayer.state_at(1)
        self.assertEqual(state_after_extend['data'], [10, 20, 30, 40])


class TestKeyConverters(unittest.TestCase):
    def test_bool_key_converter(self):
        tracker = TTTTracker()
        tracker.register_key_converters({
            bool: lambda b: 'T' if b else 'F'
        })

        class App:
            def __init__(self):
                self.data = {}
                self.tags = set()

        app = App()
        tracker.track(app, tracked_fields=['data', 'tags'])

        app.data[True] = 'yes'
        app.data[False] = 'no'
        app.tags.add(True)

        self.assertEqual(tracker.steps[0].path, ('data', 'T'))
        self.assertEqual(tracker.steps[0].forward.value, 'yes')
        self.assertEqual(tracker.steps[1].path, ('data', 'F'))
        self.assertEqual(tracker.steps[1].forward.value, 'no')
        self.assertEqual(tracker.steps[2].path, ('tags',))
        self.assertEqual(tracker.steps[2].forward.op_type, OpType.SET_ADD)
        self.assertEqual(tracker.steps[2].forward.value, 'T')

    def test_converter_must_return_str(self):
        tracker = TTTTracker()

        class BadKey:
            pass

        tracker.register_key_converters({
            BadKey: lambda _x: 123
        })

        class App:
            def __init__(self):
                self.data = {}

        app = App()
        tracker.track(app, tracked_fields=['data'])

        with self.assertRaises(TypeError):
            app.data[BadKey()] = 'x'


if __name__ == '__main__':
    unittest.main(verbosity=2)
