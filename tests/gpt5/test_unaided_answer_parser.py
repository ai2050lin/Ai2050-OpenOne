"""Engineering fixtures for abstentions and surface normalization. No model samples."""
import unittest
from unaided_colour_answer_parser import interpret

class AnswerParserTest(unittest.TestCase):
    def test_assertions_and_surface(self):
        for raw,word,style in [('RED','red','bare'),('red.','red','punctuation'),('**“grey”**.','gray','markup'),
                 ('The typical color of an apple, as it appears in daylight, is **red**.','red','sentence'),
                 ("It's usually red.",'red','sentence'),('Color: *green*.','green','sentence')]:
            with self.subTest(raw=raw):
                parsed=interpret(raw,True,'apple','color')
                self.assertEqual((parsed['value'],parsed['form']),(word,style))

    def test_refusals(self):
        for raw in ('It is not red.','It is red or green.','The skin is red.','Maybe red.',
                'If ripe, it is red.','The tomato is red.','**red*.','It is red?','not blue, red.',
                'He mentioned red.','dark red','Golden.','The apple is occasionally red.',
                'The answer contains the word red.','It is red on the outside.','red, or perhaps red.'):
            with self.subTest(raw=raw):
                self.assertIsNone(interpret(raw,True,'apple','color')['value'])
        self.assertEqual(interpret('red',False,'apple','color')['reason'],'truncated')
        self.assertEqual(interpret('Round.',True,'apple','shape')['reason'],'noncolour_response')

if __name__=='__main__':unittest.main()
