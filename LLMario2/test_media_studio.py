import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
import media_studio as media


class ImageTests(unittest.TestCase):
    def test_modes(self):
        cases=[("Find pictures of a boat","auto","find"),
               ("Find pictures of a boat","local",None),
               ("Find pictures of a boat, then create a poster","auto","combine"),
               ("Create a watercolor image of a ship","local","create"),
               ("What is 7 plus 8?","auto",None),
               ("Find photos of a tree offline","auto",None)]
        for question,mode,expected in cases:
            self.assertEqual(media.route(question,mode,'auto',[]),expected)

    def test_image_routes(self):
        for question,expected in [('Read this','vision'),('Replace the apple','edit'),('Remove the background','cutout')]:
            self.assertEqual(media.route(question,'local','auto',['photo']),expected)

    def test_private_search(self):
        with patch.object(media.web,'request') as net:
            for q,mode in [('cats','local'),('my password is secret','auto'),('https://example.org','auto')]:
                with self.assertRaises(ValueError):media.search(q,dict(mode=mode),threading.Event())
            net.assert_not_called()

    def test_blocked_redirect(self):
        with patch.object(media.web,'request',return_value=(302,{'Location':'https://blocked.org/'},b'')) as net:
            with self.assertRaises(ValueError):media.download('https://example.org/',dict(block=['blocked.org']),threading.Event())
            net.assert_called_once()

    def test_session_and_controls(self):
        with TemporaryDirectory() as tmp,patch.object(media,'root',return_value=Path(tmp)),patch.object(media,'capabilities',return_value=dict(find=True,create=True,vision=True)):
            studio=media.StudioImages()
            try:
                studio.flags=dict(vision=True,create=False,find=False)
                photo=studio.import_image(base64.b64encode(Path('brand.png').read_bytes()).decode())
                self.assertTrue(photo['preview'].startswith('data:image/'))
                self.assertEqual(studio.plan('read','local',dict(ids=[photo['id']])),'vision')
                with self.assertRaises(ValueError):studio.plan('draw a flower','auto',dict(tool='create'))
                with self.assertRaises(ValueError):studio.plan('search','auto',dict(tool='find'))
                with self.assertRaises(ValueError):studio.plan('read','auto',dict(ids=['../../anything']))
                with self.assertRaises(ValueError):studio.plan('read','auto',dict(ids=[photo['id']]*4))
            finally:studio.close()
            self.assertFalse(studio.work.exists())

    def test_cancel(self):
        stop=threading.Event()
        stop.set()
        with self.assertRaises(media.web.Stopped):media.check(stop)

    def test_preserve_subject_details(self):
        q='Find the latest luxury electric SUVs, show me their interiors, compare their designs, and generate an original concept combining their best features.'
        self.assertEqual(media.route(q,'auto','auto',[]),'combine')
        self.assertTrue(media.current_suv_comparison(q))
        self.assertIn('interior',media.picture_query(q))
        self.assertFalse(media.current_suv_comparison(q.replace('luxury','BMW luxury')))
        self.assertFalse(media.current_suv_comparison(q.replace('SUVs','SUVs in Canada')))
        self.assertIsNone(media.route(q,'local','auto',[]))

    def test_cabin_photos(self):
        doc=media.VehiclePage()
        doc.feed('<img src="/outside.jpg" alt="Blue exterior"><img src="/inside.jpg" alt="Wide dashboard"><img src="/phone.jpg" alt="Phone display">')
        self.assertEqual(doc.photos,[('/inside.jpg','Wide dashboard')])

    def test_catalog_block(self):
        with patch.object(media.web,'request') as fetch:
            with self.assertRaisesRegex(ValueError,'verify two'):
                media.manufacturer_cabins('show latest',dict(block=['cadillac.com','mbusa.com']),threading.Event())
            fetch.assert_not_called()

    def test_cited_comparison(self):
        refs=[(None,{},'Model One','Center screen',['Wide display','Options include wide display.']),
              (None,{},'Model Two','Cockpit',['33" display'])]
        text='Original curved dashboard.'
        with patch('desktop.reply',return_value=[dict(content=text)]):
            answer,prompt=media.cabin_brief(object(),'compare',refs,'notes',threading.Event())
        self.assertIn('Original curved dashboard',prompt)
        self.assertIn('optional',answer)
        self.assertIn('Model Two',answer)

    def test_matching_photo_and_option(self):
        a=(None,{},'A','Cross-cabin display',['Full display','Options include a cross-cabin display.'])
        b=(None,{},'B','Steering wheel and display',['33" Display'])
        comparison=media.display_comparison([b,a])
        self.assertIn('layout [2]',comparison)
        self.assertIn('optional',comparison)
        self.assertIn('33″',comparison)
        self.assertNotIn('leather',comparison)
