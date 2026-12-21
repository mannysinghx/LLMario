from pathlib import Path
import tempfile, threading, unittest, json
from unittest.mock import patch,MagicMock
import media_studio as media
from model_controls import profile


class ZImageTest(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            model=root/media.Z_FOLDER
            files=['transformer/0.safetensors','text_encoder/0.safetensors','vae/0.safetensors','tokenizer/tokenizer.json']
            for name in files:
                (model/name).parent.mkdir(parents=True)
                (model/name).write_bytes(b'test')
            (model/'installed.json').write_text(json.dumps(dict(model='Tongyi-MAI/Z-Image-Turbo',files=dict.fromkeys(files,4))))
            (root/'mflux-generate-z-image-turbo').touch()
            with patch.object(media,'ENV',root):
                self.assertTrue(media.z_ready(root))
                (model/files[0]).write_bytes(b'')
                self.assertFalse(media.z_ready(root))

    def test_bounds(self):
        self.assertEqual(profile({})['zSteps'],9)
        for n in [None,True,0,17,'9']:
            with self.assertRaises(ValueError):profile(dict(zSteps=n))
        self.assertEqual(profile(dict(zSteps=12))['steps'],4)
        with self.assertRaises(ValueError):media.generator_for('create',dict(generator='fake'))

    def test_generator_selection(self):
        self.assertEqual(media.generator_for('combine',{'generator':'zimage'}),'zimage')
        self.assertEqual(media.generator_for('edit',{'generator':'zimage'}),'flux')
        self.assertEqual(media.generator_for('create',{}),'flux')
        with tempfile.TemporaryDirectory() as tmp,patch.object(media,'root',return_value=Path(tmp)):
            studio=media.StudioImages()
            try:
                studio.flags={'create':True}
                with patch.object(media,'capabilities',return_value=dict(create=True,zimage=False)):
                    with self.assertRaisesRegex(ValueError,'Z-Image Turbo'):
                        studio.plan('Draw a ship','local',dict(tool='auto',generator='zimage'))
                studio.flags={'create':False}
                with patch.object(media,'capabilities',return_value=dict(create=True,zimage=True)):
                    with self.assertRaises(ValueError):
                        studio.plan('Draw a ship','local',dict(tool='create',generator='zimage'))
            finally:studio.close()

    def test_direct_and_edit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(media,'root',return_value=Path(tmp)):
            work=Path(tmp)
            prompt='Yellow canoe on a lake.\n春天'
            options=dict(generator='zimage',style='Watercolor',profile=profile(dict(generation='custom',generationText='blue',seed=0)))
            for task,command,expected,steps in [
                ('create','mflux-generate-z-image-turbo',prompt,'9'),
                ('edit','mflux-generate-flux2-edit',prompt+', blue','4')]:
                with patch.object(media.subprocess,'Popen') as popen:
                    popen.return_value=MagicMock(returncode=0)
                    popen.return_value.poll.return_value=0
                    (work/'output.png').write_bytes(b'fake PNG')
                    media.generate(task,prompt,[b'image'] if task=='edit' else [],options,threading.Event(),work)
                    cmd=popen.call_args.args[0]
                    self.assertEqual(cmd[2].name,command)
                    self.assertEqual(cmd[cmd.index('--steps')+1],steps)
                    self.assertEqual(cmd[cmd.index('--seed')+1],'0')
                    self.assertEqual((work/'prompt.txt').read_text(),expected)
                    self.assertEqual(popen.call_args.kwargs['env']['HF_HUB_OFFLINE'],'1')
                    self.assertIn('--no-exif',cmd)
                    self.assertNotIn(prompt,cmd)
            with self.assertRaisesRegex(ValueError,'Shorten'):
                media.generate('create','x'*2001,[],options,threading.Event(),work)

    def test_memory_settles_after_unload(self):
        import window
        stop=MagicMock()
        stop.wait.return_value=False
        with patch.object(window.desktop.pc,'available',side_effect=[0,1,11]):
            self.assertTrue(window.wait_for_memory(10,stop))
        self.assertEqual(stop.wait.call_count,2)
        with patch.object(window.desktop.pc,'available',return_value=0):
            self.assertFalse(window.wait_for_memory(10,stop,0))

    def test_reload_error_keeps_generated_turn(self):
        import queue,window
        from contextlib import nullcontext
        from types import SimpleNamespace
        host=SimpleNamespace(jobs=queue.Queue(),events=queue.Queue(),stop=threading.Event(),
                             closing=False,images=MagicMock())
        host.images.run.return_value=('Saved image','Z-Image Turbo')
        host.jobs.put(('open',(Path('example.gguf'),8192,'auto',None,'auto')))
        host.jobs.put(('media',('create','Draw a tree',dict(generator='zimage'),{},[])))
        host.jobs.put(('quit',None))
        session=nullcontext((SimpleNamespace(controls={}),dict(path='example.gguf'),
                            dict(context=8192,route='metal',fallback=False),'auto',None))
        with patch.object(window.desktop,'session',side_effect=[session,MemoryError('No room')]), \
             patch.object(window.desktop.pc,'available',return_value=0), \
             patch.object(window.desktop.pc,'admission',return_value=1), \
             patch.object(window,'wait_for_memory',return_value=True):
            window.Chat.loop(host)
        events=dict(host.events.queue)
        self.assertIn('No room',events['mediaUnloaded'])
        self.assertIn('done',events)
        self.assertEqual(events['turns'][0][-1]['content'],'Saved image')
        self.assertNotIn('error',events)

    def test_combined_task_keeps_chat_through_planning(self):
        import queue,window
        from contextlib import contextmanager
        from types import SimpleNamespace
        host=SimpleNamespace(jobs=queue.Queue(),events=queue.Queue(),stop=threading.Event(),
                             closing=False,images=MagicMock())
        order=[]
        endpoint=SimpleNamespace(controls={})
        @contextmanager
        def session(*args):
            order.append('open')
            try:yield endpoint,dict(path='test.gguf'),dict(context=8192,route='metal',fallback=False),'auto',None
            finally:order.append('close')
        def run(task,q,opts,options,ep,stop,emit,before_render):
            self.assertIs(ep,endpoint)
            order.append('brief')
            before_render()
            order.append('render')
            return 'Created','Z-Image Turbo'
        host.images.run.side_effect=run
        host.jobs.put(('open',(Path('test.gguf'),8192,'auto',None,'auto')))
        host.jobs.put(('media',('combine','Compare and create',dict(generator='zimage'),{},[])))
        host.jobs.put(('quit',None))
        with patch.object(window.desktop,'session',session),patch.object(window.desktop.pc,'available',return_value=6<<30), \
             patch.object(window.desktop.pc,'admission',return_value=1),patch.object(window,'wait_for_memory',return_value=True):
            window.Chat.loop(host)
        self.assertEqual(order,['open','brief','close','render','open','close'])
        self.assertIn('done',dict(host.events.queue))
