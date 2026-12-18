from collections import defaultdict
from skidl import Pin, Part, Alias, SchLib, SKIDL, TEMPLATE

from skidl.pin import pin_types

SKIDL_lib_version = '0.0.1'

magnetic_afe = SchLib(tool=SKIDL).add_parts(*[
        Part(**{ 'name':'METGLAS-2714A', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'METGLAS-2714A'}), 'ref_prefix':'T', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'flux concentrator (2 pieces, gap-modulated)', 'datasheet':None, 'pins':[
            Pin(num='1',name='FLUX_IN',func=pin_types.PASSIVE),
            Pin(num='2',name='FLUX_OUT',func=pin_types.PASSIVE)] }),
        Part(**{ 'name':'TMR2901', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'TMR2901'}), 'ref_prefix':'S', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'TMR linear magnetic sensor', 'datasheet':None, 'pins':[
            Pin(num='1',name='VSUPPLY',func=pin_types.PWRIN),
            Pin(num='2',name='GND',func=pin_types.PWRIN),
            Pin(num='3',name='OUTP',func=pin_types.OUTPUT),
            Pin(num='4',name='OUTN',func=pin_types.OUTPUT),
            Pin(num='5',name='NC1',func=pin_types.NOCONNECT),
            Pin(num='6',name='NC2',func=pin_types.NOCONNECT)] }),
        Part(**{ 'name':'INA333AIDGKR', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'INA333AIDGKR'}), 'ref_prefix':'U', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'precision in-amp', 'datasheet':None, 'pins':[
            Pin(num='1',name='REF',func=pin_types.INPUT),
            Pin(num='2',name='VIN-',func=pin_types.INPUT),
            Pin(num='3',name='VIN+',func=pin_types.INPUT),
            Pin(num='4',name='V+',func=pin_types.PWRIN),
            Pin(num='5',name='V-',func=pin_types.PWRIN),
            Pin(num='6',name='RG',func=pin_types.PASSIVE),
            Pin(num='7',name='RG2',func=pin_types.PASSIVE),
            Pin(num='8',name='VO',func=pin_types.OUTPUT)] }),
        Part(**{ 'name':'1k', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'1k'}), 'ref_prefix':'R', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'chip resistor', 'datasheet':None, 'pins':[
            Pin(num='1',name='1',func=pin_types.PASSIVE),
            Pin(num='2',name='2',func=pin_types.PASSIVE)] }),
        Part(**{ 'name':'DRV2700RGPR', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'DRV2700RGPR'}), 'ref_prefix':'U', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'piezo driver, integrated 105 V boost', 'datasheet':None, 'pins':[
            Pin(num='1',name='VIN',func=pin_types.PWRIN),
            Pin(num='2',name='GND',func=pin_types.PWRIN),
            Pin(num='3',name='IN1',func=pin_types.INPUT),
            Pin(num='4',name='IN2',func=pin_types.INPUT),
            Pin(num='5',name='OUT1',func=pin_types.OUTPUT),
            Pin(num='6',name='OUT2',func=pin_types.OUTPUT),
            Pin(num='7',name='VBOOST',func=pin_types.PASSIVE),
            Pin(num='8',name='SW',func=pin_types.PASSIVE),
            Pin(num='9',name='GND2',func=pin_types.PWRIN),
            Pin(num='10',name='NC1',func=pin_types.NOCONNECT)] }),
        Part(**{ 'name':'1u', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'1u'}), 'ref_prefix':'C', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'chip capacitor', 'datasheet':None, 'pins':[
            Pin(num='1',name='1',func=pin_types.PASSIVE),
            Pin(num='2',name='2',func=pin_types.PASSIVE)] }),
        Part(**{ 'name':'PZT-5A-STACK', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'PZT-5A-STACK'}), 'ref_prefix':'Y', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'stacked piezo actuator', 'datasheet':None, 'pins':[
            Pin(num='1',name='P',func=pin_types.PASSIVE),
            Pin(num='2',name='N',func=pin_types.PASSIVE)] }),
        Part(**{ 'name':'DRV8837CDSGR', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'DRV8837CDSGR'}), 'ref_prefix':'U', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'low-voltage H-bridge', 'datasheet':None, 'pins':[
            Pin(num='1',name='IN1',func=pin_types.INPUT),
            Pin(num='2',name='IN2',func=pin_types.INPUT),
            Pin(num='3',name='VCC',func=pin_types.PWRIN),
            Pin(num='4',name='GND',func=pin_types.PWRIN),
            Pin(num='5',name='OUT1',func=pin_types.OUTPUT),
            Pin(num='6',name='OUT2',func=pin_types.OUTPUT),
            Pin(num='7',name='VMS',func=pin_types.PWRIN),
            Pin(num='8',name='SLEEP',func=pin_types.INPUT)] }),
        Part(**{ 'name':'SHAKE-COIL', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'SHAKE-COIL'}), 'ref_prefix':'L', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'orthogonal magnetic shaking coil', 'datasheet':None, 'pins':[
            Pin(num='1',name='1',func=pin_types.PASSIVE),
            Pin(num='2',name='2',func=pin_types.PASSIVE)] }),
        Part(**{ 'name':'MAIN-B2B-15P', 'dest':TEMPLATE, 'tool':SKIDL, 'aliases':Alias({'MAIN-B2B-15P'}), 'ref_prefix':'J', 'fplist':None, 'footprint':None, 'keywords':None, 'description':'15-pin connector', 'datasheet':None, 'pins':[
            Pin(num='1',name='P1',func=pin_types.PASSIVE),
            Pin(num='2',name='P2',func=pin_types.PASSIVE),
            Pin(num='3',name='P3',func=pin_types.PASSIVE),
            Pin(num='4',name='P4',func=pin_types.PASSIVE),
            Pin(num='5',name='P5',func=pin_types.PASSIVE),
            Pin(num='6',name='P6',func=pin_types.PASSIVE),
            Pin(num='7',name='P7',func=pin_types.PASSIVE),
            Pin(num='8',name='P8',func=pin_types.PASSIVE),
            Pin(num='9',name='P9',func=pin_types.PASSIVE),
            Pin(num='10',name='P10',func=pin_types.PASSIVE),
            Pin(num='11',name='P11',func=pin_types.PASSIVE),
            Pin(num='12',name='P12',func=pin_types.PASSIVE),
            Pin(num='13',name='P13',func=pin_types.PASSIVE),
            Pin(num='14',name='P14',func=pin_types.PASSIVE),
            Pin(num='15',name='P15',func=pin_types.PASSIVE)] })])