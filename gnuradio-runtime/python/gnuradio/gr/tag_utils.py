"""
Conversions between stream tags and Python objects.

A stream tag, a gr.tag_t, marks one item of a stream: it has the offset of
the item, counted from the start of the stream, a key and a value, which
are PMTs, and the srcid, a PMT that tells who made the tag. The functions
of this module are available as gr.tag_to_python and gr.python_to_tag.

    >>> tag = gr.python_to_tag((10, pmt.intern("freq"), pmt.from_double(915e6)))
    >>> ptag = gr.tag_to_python(tag)
    >>> ptag.offset, ptag.key, ptag.value
    (10, 'freq', 915000000.0)
"""

import pmt

from . import gr_python as gr


class PythonTag(object):
    """
    Python container for tags

    It has the attributes of a gr.tag_t, with Python values in place of
    PMTs: offset, key, value and srcid. tag_to_python() returns one. A new
    one is empty:

        >>> ptag = gr.PythonTag()
        >>> ptag.offset, ptag.key, ptag.value, ptag.srcid
        (None, None, None, False)
    """

    def __init__(self):
        self.offset = None
        self.key = None
        self.value = None
        self.srcid = False


def tag_to_python(tag):
    """
    Convert a stream tag to a Python-readable object

    Returns a PythonTag with the offset of the tag, and its key, value and
    srcid converted with pmt.to_python(): the key is a str, the value
    whatever the PMT holds. The srcid of a tag that has none is False.

        >>> tag = gr.tag_t()
        >>> tag.offset = 10
        >>> tag.key = pmt.intern("freq")
        >>> tag.value = pmt.from_double(915e6)
        >>> ptag = gr.tag_to_python(tag)
        >>> ptag.offset, ptag.key, ptag.value, ptag.srcid
        (10, 'freq', 915000000.0, False)

    The work function of a block gets the tags of its input from
    self.get_tags_in_window(which_input, 0, len(input_items[which_input])),
    see gr.gateway.gateway_block.
    """
    newtag = PythonTag()
    newtag.offset = tag.offset
    newtag.key = pmt.to_python(tag.key)
    newtag.value = pmt.to_python(tag.value)
    newtag.srcid = pmt.to_python(tag.srcid)
    return newtag


def python_to_tag(tag_struct):
    """
    Convert a Python list/tuple/dictionary to a stream tag.

    When using a list or tuple format, this function expects the format:
      tag_struct[0] --> tag's offset (as an integer)
      tag_struct[1] --> tag's key (as a PMT)
      tag_struct[2] --> tag's value (as a PMT)
      tag_struct[3] --> tag's srcid (as a PMT)

    When using a dictionary, we specify the dictionary keys using:
      tag_struct['offset'] --> tag's offset (as an integer)
      tag_struct['key'] --> tag's key (as a PMT)
      tag_struct['value'] --> tag's value (as a PMT)
      tag_struct['srcid'] --> tag's srcid (as a PMT)

    If the function can take the Python object and successfully
    construct a tag, it will return the tag. Otherwise, it will return
    None.

    A list or tuple has three or four elements; with three, the srcid is
    pmt.PMT_F. A dictionary need not have all four keys.

        >>> tag = gr.python_to_tag((10, pmt.intern("freq"), pmt.from_double(915e6)))
        >>> tag.offset, tag.key, tag.value, tag.srcid
        (10, freq, 9.15e+08, #f)
        >>> tag = gr.python_to_tag({'offset': 10, 'key': pmt.intern("freq"),
        ...                         'value': pmt.from_double(915e6), 'srcid': pmt.intern("me")})
        >>> tag.offset, tag.key, tag.value, tag.srcid
        (10, freq, 9.15e+08, me)

    The offset has to be an int, and key, value and srcid have to be PMTs:
    Python values are not converted. An element of another type is not
    used, and that field of the tag keeps its default, which is 0 for the
    offset, the null PMT for key and value and pmt.PMT_F for the srcid.
    None is returned if no element could be used, and for a list or tuple
    of another length.

        >>> tag = gr.python_to_tag((10, "freq", 915e6))
        >>> tag.offset, tag.key, tag.value
        (10, (), ())
        >>> gr.python_to_tag(("10", "freq", 915e6)) is None
        True
        >>> gr.python_to_tag((10, pmt.intern("freq"))) is None
        True

    A block puts the tag on its output with self.add_item_tag(which_output, tag).
    """
    good = False
    tag = gr.tag_t()
    if(type(tag_struct) == dict):
        if('offset' in tag_struct):
            if(isinstance(tag_struct['offset'], int)):
                tag.offset = tag_struct['offset']
                good = True

        if('key' in tag_struct):
            if(isinstance(tag_struct['key'], pmt.pmt_base)):
                tag.key = tag_struct['key']
                good = True

        if('value' in tag_struct):
            if(isinstance(tag_struct['value'], pmt.pmt_base)):
                tag.value = tag_struct['value']
                good = True

        if('srcid' in tag_struct):
            if(isinstance(tag_struct['srcid'], pmt.pmt_base)):
                tag.srcid = tag_struct['srcid']
                good = True

    elif(type(tag_struct) == list or type(tag_struct) == tuple):
        if(len(tag_struct) == 4):
            if(isinstance(tag_struct[0], int)):
                tag.offset = tag_struct[0]
                good = True

            if(isinstance(tag_struct[1], pmt.pmt_base)):
                tag.key = tag_struct[1]
                good = True

            if(isinstance(tag_struct[2], pmt.pmt_base)):
                tag.value = tag_struct[2]
                good = True

            if(isinstance(tag_struct[3], pmt.pmt_base)):
                tag.srcid = tag_struct[3]
                good = True

        elif(len(tag_struct) == 3):
            if(isinstance(tag_struct[0], int)):
                tag.offset = tag_struct[0]
                good = True

            if(isinstance(tag_struct[1], pmt.pmt_base)):
                tag.key = tag_struct[1]
                good = True

            if(isinstance(tag_struct[2], pmt.pmt_base)):
                tag.value = tag_struct[2]
                good = True

            tag.srcid = pmt.PMT_F

    if(good):
        return tag
    else:
        return None
