import io
import json
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import desktop
import media_studio
import model_controls as controls
import web_research as web


class Profiles(unittest.TestCase):
    def test_defaults_and_isolation(self):
        first=controls.profile({'imageFilter':'off','temperature':0,'seed':0})
        second=controls.profile({})
        self.assertEqual(second['imageFilter'],'strict')
        self.assertEqual(first['webFilter'],'default')
        self.assertIsNone(second['temperature'])
        self.assertEqual(second['chat'],'optimized')

    def test_reject_invalid(self):
        for value in [{'temperature':float('nan')},{'limit':True},{'limit':0},{'seed':-1},
                      {'steps':9},{'vision':'custom'},{'generation':'custom','generationText':' '},
                      {'instructions':'x'*4001},{'provider':'untrusted'},{'imageFilter':'none'}]:
            with self.subTest(value=list(value)),self.assertRaises(ValueError):
                controls.profile(value)

    def test_filtered_search(self):
        stop=threading.Event()
        for level,num in [('strict','2'),('moderate','1'),('off','0')]:
            profile=controls.profile(dict(webFilter=level,instructions='private instructions'))
            options=dict(mode='auto',profile=profile,provider='SearXNG')
            with patch.object(web,'request',return_value=(200,{},b'{"results":[{}]}')) as net:
                web.search('boats',options,stop)
                data=parse_qs(net.call_args.kwargs['payload'].decode())
                self.assertEqual(data['safesearch'],[num])
                self.assertNotIn('private',str(net.call_args))
                with self.assertRaisesRegex(ValueError,'No readable'):
                    media_studio.search('boats',options,stop)
                self.assertEqual(parse_qs(net.call_args.kwargs['payload'].decode())['safesearch'],['2'])
                options.update(provider='Brave',key='fake')
                web.search('boats',options,stop)
                self.assertEqual(parse_qs(urlsplit(net.call_args.args[0]).query)['safesearch'],[level])
                options.update(provider='Tavily')
                with self.assertRaisesRegex(ValueError,'Provider default'):
                    web.search('boats',options,stop)

    def test_web_choices_keep_protection(self):
        docs=[dict(domain='example.org',title='Example',kind='page',date='',text='Sample')]
        system,_=web.grounded('test',docs,4096,dict(evidence='background',citations='cards'))
        self.assertIn('Background',system)
        self.assertIn('Omit inline',system)
        self.assertIn('untrusted',system)

    def test_reasoning_time_in_rate(self):
        import window
        stats=window.ReplyStats(None)
        stats.reasoned=True
        stats.observe(40,0,45,.57,.75,"stop")
        self.assertIn("60.0 tokens/s overall",stats.text)
        self.assertIn("0.57s to first text",stats.text)

    def test_reply_overrides(self):
        endpoint=desktop.Endpoint('http://localhost','key',None)
        for limit,done in [(8,True),(None,True),(8,False)]:
            packet={'choices':[{'delta':{'content':'partial'},'finish_reason':'length'}]}
            stream=b'data: '+json.dumps(packet).encode()+b'\n'
            if done:stream+=b'data: [DONE]\n'
            with patch.object(desktop.local,'open',return_value=io.BytesIO(stream)) as request:
                def run():
                    return desktop.reply(endpoint,[],'Hello',emit=lambda part:None,temperature=.4,limit=limit)
                if limit and done:
                    self.assertEqual(run()[-1]['content'],'partial')
                    body=json.loads(request.call_args.args[0].data)
                    self.assertEqual(body['max_tokens'],8)
                    self.assertEqual(body['temperature'],.4)
                else:
                    with self.assertRaises(ValueError):run()
